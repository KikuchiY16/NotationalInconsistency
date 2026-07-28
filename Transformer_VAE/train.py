import sys, os
"""ver 12 - 4
・共通のModelを使うように変更
・train, valは必ず複数セット
・train, valのiterは
"""

os.environ.setdefault("TOOLS_DIR", "/workspace/Transformers_VAE")
sys.path += [os.environ["TOOLS_DIR"]]
import pickle
import time
import yaml
from addict import Dict
import numpy as np
import pandas as pd
import torch
import random
import shutil
from collections import defaultdict
from tqdm import tqdm
import csv

from tools.notice import notice, noticeerror
from tools.path import make_result_dir, timestamp
from tools.logger import default_logger
from tools.args import load_config2, subs_vars
from models.earlystopping import EarlyStopping
from models.dataset import get_dataloader
from models.accumulator import get_accumulator, NumpyAccumulator
from models.metric import get_metric
from models.optimizer import get_optimizer, get_scheduler
from models.process import get_process
from tools.tools import nullcontext
from models.hooks import AlarmHook, hook_type2class, get_hook
from models import Model

def save_rstate(dirname):
    os.makedirs(dirname, exist_ok=True)
    with open(f"{dirname}/random.pkl", 'wb') as f:
        pickle.dump(random.getstate(), f)
    with open(f"{dirname}/numpy.pkl", 'wb') as f:
        pickle.dump(np.random.get_state(), f)
    torch.save(torch.get_rng_state(), f"{dirname}/torch.pt")
    torch.save(torch.cuda.get_rng_state_all(), f"{dirname}/cuda.pt")
def set_rstate(config):
    if 'random' in config:
        with open(config.random, 'rb') as f:
            random.setstate(pickle.load(f))
    if 'numpy' in config:
        with open(config.numpy, 'rb') as f: 
            np.random.set_state(pickle.load(f))
    if 'torch' in config:
        torch.set_rng_state(torch.load(config.torch))
    if 'cuda' in config:
        torch.cuda.set_rng_state_all(torch.load(config.cuda))
        
class NoticeAlarmHook(AlarmHook):
    def __init__(self, logger, studyname=None, **kwargs):
        super().__init__(logger=logger, **kwargs)
        if studyname is None:
            logger.warning("studyname not specified in NoticeAlarm.")
            studyname =  "(study noname)"
        self.studyname = studyname
    def ring(self, batch, model):
        print("ring")

hook_type2class['notice_alarm'] = NoticeAlarmHook

def main(config):

    # make training
    ## replacement of config: add more when needed
    config = subs_vars(config, {"$TIMESTAMP": timestamp()})
    trconfig = config.training
    result_dir = make_result_dir(**trconfig.result_dir)
    logger = default_logger(result_dir+"/log.txt", trconfig.verbose.loglevel.stream, trconfig.verbose.loglevel.file)
    with open(result_dir+"/config.yaml", mode='w') as f:
        yaml.dump(config.to_dict(), f, sort_keys=False)
    

    # environment
    ## device
    DEVICE = torch.device('cuda', index=trconfig.gpuid or 0) \
        if torch.cuda.is_available() else torch.device('cpu')
    logger.warning(f"DEVICE: {DEVICE}")
    ## detect anomaly
    if trconfig.detect_anomaly:
        torch.autograd.set_detect_anomaly(True)
    ## deterministic
    if trconfig.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms = True
        torch.backends.cudnn.benchmark = False
    
    # prepare data
    dl_train = get_dataloader(logger=logger, device=DEVICE, **trconfig.data.train)
    dls_val = {name: get_dataloader(logger=logger, device=DEVICE, **dl_val_config)
        for name, dl_val_config in trconfig.data.vals.items()}
    
    # prepare model
    if 'model_seed' in trconfig:
        random.seed(trconfig.model_seed)
        np.random.seed(trconfig.model_seed)
        torch.manual_seed(trconfig.model_seed)
        torch.cuda.manual_seed(trconfig.model_seed)
    model = Model(logger=logger, **config.model)
    if trconfig.init_weight:
        model.load(**trconfig.init_weight)
    model.to(DEVICE)

    #model.load("/workspace/Transformers_VAE/results/231216_normal/models/200000")
    model.load(trconfig.model_dir,strict=False)
    optimizer = get_optimizer(params=model.parameters(), **trconfig.optimizer)
    if trconfig.optimizer_init_weight:
        optimizer.load_state_dict(torch.load(trconfig.optimizer_init_weight))
    train_processes = [get_process(**process) for process in trconfig.train_loop]
    class SchedulerAlarmHook(AlarmHook):
        def __init__(self, scheduler, **kwargs):
            super().__init__(**kwargs)
            scheduler.setdefault('last_epoch', dl_train.step - 1)
            self.scheduler = get_scheduler(optimizer, **scheduler)
        def ring(self, batch, model):
            self.scheduler.step()
    hook_type2class['scheduler_alarm'] = SchedulerAlarmHook
    
    #es = EarlyStopping(patience=5)

    # Prepare abortion
    abort_step = trconfig.abortion.step or float('inf')
    abort_epoch = trconfig.abortion.epoch or float('inf')
    abort_time = trconfig.abortion.time or float('inf')

    # Prepare metrics
    accumulators = [ get_accumulator(logger=logger, **acc_config) for acc_config in trconfig.accumulators ]
    idx_accumulator = NumpyAccumulator(logger, input='idx', org_type='numpy')
    metrics = [ get_metric(logger=logger, name=name, **met_config) for name, met_config in trconfig.metrics.items() ]
    scores_df = pd.read_csv(trconfig.stocks.score_df, index_col="Step") \
        if trconfig.stocks.score_df else  pd.DataFrame(columns=[], dtype=float)
    val_processes = [get_process(**process) for process in trconfig.val_loop]
    if trconfig.val_loop_add_train: 
        val_processes = train_processes + val_processes
    class ValidationAlarmHook(AlarmHook):
        eval_steps = []
        def ring(self, batch, model):
            step = batch['step']
            if step in self.eval_steps: return
            self.logger.info(f"Validating step{step:7} ...")
            model.eval()
            ## evaluation
            for x in metrics+accumulators+[idx_accumulator]: x.init()
            with torch.no_grad():
                for key, dl in dls_val.items():
                    for metric in metrics:
                        metric.set_val_name(key)
                    for batch0 in dl:
                        batch0 = model(batch0, processes=val_processes)
                        for x in metrics+accumulators+[idx_accumulator]:
                            x(batch0)
                        del batch0
                        torch.cuda.empty_cache()
                    
            ## calculate & save score
            scores = {}
            for metric in metrics: scores = metric.calc(scores)
            batch.update(scores)
            for score_lb, score in scores.items():
                self.logger.info(f"  {score_lb:20}: {score:.3f}")
                scores_df.loc[step, score_lb] = score
            scores_df.to_csv(result_dir+"/val_score.csv", index_label="Step")

            ## save accumulated
            idx = idx_accumulator.accumulate()
            idx = np.argsort(idx)

            for accumulator in accumulators:
                accumulator.save(f"{result_dir}/accumulates/{accumulator.input}/{step}", indices=idx)
                
                
            #if es.step(scores["Perfect accuracy"]):
            #    batch['end'] = True
            ## save steps
            self.eval_steps.append(step)
            model.train()
    hook_type2class['validation_alarm'] = ValidationAlarmHook

    # prepare checkpoint
    ## alarmが複数の場合を考えるとcheckpoint_stepsは共通のほうがよい?
    class CheckpointAlarm(AlarmHook):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            os.makedirs(f"{result_dir}/checkpoints", exist_ok=True)
            self.checkpoint_steps = []
        def ring(self, batch, model: Model):
            #if batch['step'] in self.checkpoint_steps: return
            #checkpoint_dir = f"{result_dir}/checkpoints/{batch['step']}"
            #logger.info(f"Making checkpoint at step {batch['step']:6>}...")
            #if len(self.checkpoint_steps) > 0:
            #    shutil.rmtree(f"{result_dir}/checkpoints/{self.checkpoint_steps[-1]}/")
            #os.makedirs(checkpoint_dir, exist_ok=True)
            #model.save_state_dict(f"{result_dir}/models/{batch['step']}")
            #torch.save(optimizer.state_dict(), f"{checkpoint_dir}/optimizer.pth")
            #dl_train.checkpoint(f"{checkpoint_dir}/dataloader_train")
            #scores_df.to_csv(checkpoint_dir+"/val_score.csv", index_label="Step")
            #save_rstate(f"{checkpoint_dir}/rstate")
            #self.checkpoint_steps.append(batch['step'])
            print("ring")
    hook_type2class['checkpoint_alarm'] = CheckpointAlarm
    pre_hooks = [get_hook(logger=logger, result_dir=result_dir, **hconfig) for hconfig in trconfig.pre_hooks.values()]
    post_hooks = [get_hook(logger=logger, result_dir=result_dir, **hconfig) for hconfig in trconfig.post_hooks.values()]

    # load random state
    set_rstate(trconfig.rstate)

    # training
    training_start = time.time()
    logger.info("Training started.")
    print("Start")
    with (tqdm(total=None, initial=dl_train.step) if trconfig.verbose.show_tqdm else nullcontext()) as pbar:
        now = time.time()
        optimizer.zero_grad()
        while True:

            batch = {'step': dl_train.step, 'epoch': dl_train.epoch}
            for hook in pre_hooks:
                hook(batch, model)
            
            if dl_train.step >= abort_step \
                or now - training_start >= abort_time \
                or dl_train.epoch >= abort_epoch:
                logger.warning(f"Use of abort_step, abort_time, abort_epoch is deprecated. Use AbortHook instead.")
                batch['end'] = True
            if 'end' in batch:
                break

            # training
            batch = dl_train.get_batch(batch)
            start = time.time()
            batch = model(batch, processes=train_processes)
            loss = sum(batch[loss_name] for loss_name in trconfig.loss_names)
            if trconfig.regularize_loss.normalize:
                loss = loss / loss.detach()
            try:
                loss.backward()
            except Exception as e:
                os.makedirs(f"{result_dir}/error/batch", exist_ok=True)
                for key, value in batch.items():
                    if isinstance(value, torch.Tensor):
                        torch.save(value, f"{result_dir}/error/batch/{key}.pt")
                    else:
                        with open(f"{result_dir}/error/batch/{key}.pkl", 'wb') as f:
                            pickle.dump(value, f)
                model.save_state_dict(f"{result_dir}/error/model")
                raise e

            # test: see gradients
            grad_max = grad_min = 0
            grad_mean = 0
            grad_numel = 0
            for p in model.parameters():
                if p.grad is None: continue
                grad_mean += torch.sum(p.grad**2)
                grad_numel += p.grad.numel()
                grad_max = max(grad_max, p.grad.max().item())
                grad_min = min(grad_min, p.grad.min().item())
            batch['grad_mean'] = grad_mean / grad_numel if grad_numel > 0 else 0.
            batch['grad_max'] = grad_max
            batch['grad_min'] = grad_min
            
            if trconfig.regularize_loss.clip_grad_norm:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 
                max_norm=trconfig.regularize_loss.clip_grad_norm, error_if_nonfinite=True)
            if trconfig.regularize_loss.clip_grad_value:
                torch.nn.utils.clip_grad_value_(model.parameters(),
                clip_value=trconfig.regularize_loss.clip_grad_value)
            if dl_train.step % trconfig.schedule.opt_freq == 0:
                optimizer.step()
                optimizer.zero_grad()
            batch['time'] = time.time() - start
                
            for hook in post_hooks:
                hook(batch, model)
            del batch, loss
            torch.cuda.empty_cache()
            if pbar is not None: pbar.update(1)
    for hook in pre_hooks+post_hooks:
        hook(batch, model)

def main2(name,config):
    ## replacement of config: add more when needed
    config = subs_vars(config, {"$TIMESTAMP": timestamp()})
    trconfig = config.training
    result_d =  trconfig.result_dir
    
    P = np.load(result_d.dirname + "/accumulates/forced/0.npy")
    P_ten = torch.tensor(P)
    
    pr = trconfig.data.vals.base.datasets.datasets.target.path_list
    prr = trconfig.data.vals.base.datasets.datasets.input.path_list
    with open(pr, mode="rb") as f:
        hoge = pickle.load(f)
    with open(prr, mode="rb") as f:
        hoge2 = pickle.load(f)
    P_d = np.load(result_d.dirname + "/accumulates/dec_output/0.npy")
    P_dec = torch.tensor(P_d)

    print(len(hoge))
    # 対応表
    mapping = {'<padding>': 0, '<start>': 1, '<end>': 2, '[Si': 3, '[Sc': 4, '[Ni': 5, '[In': 6, '[Sn': 7, '@@': 8, 'He': 9, 'Li': 10, 'Be': 11, 'Ne': 12, 'Na': 13, 'Mg': 14, 'Al': 15, 'Cl': 16, 'Ar': 17, 'Ca': 18, 'Ti': 19, 'Cr': 20, 'Mn': 21, 'Fe': 22, 'Co': 23, 'Cu': 24, 'Zn': 25, 'Ga': 26, 'Ge': 27, 'As': 28, 'Se': 29, 'Br': 30, 'Kr': 31, 'Rb': 32, 'Sr': 33, 'Zr': 34, 'Nb': 35, 'Mo': 36, 'Tc': 37, 'Ru': 38, 'Rh': 39, 'Pd': 40, 'Ag': 41, 'Cd': 42, 'Sb': 43, 'Te': 44, 'Xe': 45, 'Cs': 46, 'Ba': 47, 'La': 48, 'Ce': 49, 'Pr': 50, 'Nd': 51, 'Pm': 52, 'Sm': 53, 'Eu': 54, 'Gd': 55, 'Tb': 56, 'Dy': 57, 'Ho': 58, 'Er': 59, 'Tm': 60, 'Yb': 61, 'Lu': 62, 'Hf': 63, 'Ta': 64, 'Re': 65, 'Os': 66, 'Ir': 67, 'Pt': 68, 'Au': 69, 'Hg': 70, 'Tl': 71, 'Pb': 72, 'Bi': 73, 'Po': 74, 'At': 75, 'Rn': 76, 'Fr': 77, 'Ra': 78, 'Ac': 79, 'Th': 80, 'Pa': 81, 'se': 82, 'te': 83, '0': 84, '1': 85, '2': 86, '3': 87, '4': 88, '5': 89, '6': 90, '7': 91, '8': 92, '9': 93, '(': 94, ')': 95, '[': 96, ']': 97, ':': 98, '=': 99, '@': 100, '+': 101, '/': 102, '\\': 103, '.': 104, '-': 105, '#': 106, '%': 107, 'c': 108, 'i': 109, 'o': 110, 'n': 111, 'p': 112, 's': 113, 'b': 114, 'H': 115, 'B': 116, 'C': 117, 'N': 118, 'O': 119, 'F': 120, 'P': 121, 'S': 122, 'K': 123, 'V': 124, 'Y': 125, 'I': 126, 'W': 127, 'U': 128}
    #mapping = {'<padding>': 0, '<start>': 1, '<end>': 2, '[=Branch1]': 3, '[#Branch2]': 4, '[#Branch1]': 5, '[=Branch2]': 6, '[Branch1]': 7, '[Branch2]': 8, '[-/Ring2]': 9, '[-\\Ring2]': 10, '[-/Ring1]': 11, '[-\\Ring1]': 12, '[=Ring1]': 13, '[=Ring2]': 14, '[/C@@H1]': 15, '[\\C@@H1]': 16, '[=P@@H1]': 17, '[=S@@+1]': 18, '[/CH1-1]': 19, '[/CH2-1]': 20, '[Ring1]': 21, '[C@@H1]': 22, '[Ring2]': 23, '[\\C@H1]': 24, '[N@@+1]': 25, '[/C@H1]': 26, '[CH1-1]': 27, '[B@@-1]': 28, '[P@@H1]': 29, '[BH2-1]': 30, '[BH3-1]': 31, '[S@@+1]': 32, '[BH1-1]': 33, '[CH2-1]': 34, '[=S@+1]': 35, '[=P@H1]': 36, '[18OH1]': 37, '[P@@+1]': 38, '[S@@H1]': 39, '[C@H1]': 40, '[=N+1]': 41, '[/C@@]': 42, '[=N-1]': 43, '[=S@@]': 44, '[#N+1]': 45, '[/NH1]': 46, '[=S+1]': 47, '[/N+1]': 48, '[N@+1]': 49, '[\\C@@]': 50, '[/S@@]': 51, '[=P@@]': 52, '[\\S@@]': 53, '[\\N+1]': 54, '[\\NH1]': 55, '[S@+1]': 56, '[\\O-1]': 57, '[=O+1]': 58, '[P@H1]': 59, '[\\S+1]': 60, '[/OH0]': 61, '[=NH0]': 62, '[B@-1]': 63, '[Cl+2]': 64, '[/C-1]': 65, '[Br+1]': 66, '[=17O]': 67, '[=SH1]': 68, '[=P+1]': 69, '[/P@@]': 70, '[#C-1]': 71, '[/CH0]': 72, '[Br+2]': 73, '[=PH1]': 74, '[\\P@@]': 75, '[\\C+1]': 76, '[/O-1]': 77, '[=CH0]': 78, '[/S+1]': 79, '[\\OH0]': 80, '[/C+1]': 81, '[\\CH0]': 82, '[P@+1]': 83, '[S@H1]': 84, '[NH1]': 85, '[N+1]': 86, '[O-1]': 87, '[C@@]': 88, '[/Cl]': 89, '[/Br]': 90, '[CH0]': 91, '[S@@]': 92, '[\\Cl]': 93, '[N-1]': 94, '[C-1]': 95, '[P@@]': 96, '[=S@]': 97, '[B-1]': 98, '[CH2]': 99, '[\\Br]': 100, '[S+1]': 101, '[CH1]': 102, '[\\C@]': 103, '[OH0]': 104, '[/S@]': 105, '[/C@]': 106, '[NH0]': 107, '[P+1]': 108, '[N@@]': 109, '[=P@]': 110, '[PH1]': 111, '[\\P@]': 112, '[\\S@]': 113, '[SH1]': 114, '[C+1]': 115, '[I+3]': 116, '[/P@]': 117, '[O+1]': 118, '[SH3]': 119, '[I+1]': 120, '[=C]': 121, '[=O]': 122, '[C@]': 123, '[#C]': 124, '[#N]': 125, '[=N]': 126, '[/C]': 127, '[\\C]': 128, '[Cl]': 129, '[Br]': 130, '[=S]': 131, '[S@]': 132, '[/N]': 133, '[\\N]': 134, '[\\S]': 135, '[/O]': 136, '[/S]': 137, '[\\O]': 138, '[P@]': 139, '[=P]': 140, '[/F]': 141, '[\\F]': 142, '[\\I]': 143, '[N@]': 144, '[/B]': 145, '[\\B]': 146, '[=B]': 147, '[/I]': 148, '[\\P]': 149, '[/P]': 150, '[#P]': 151, '[#S]': 152, '[Si]': 153, '[C]': 154, '[N]': 155, '[S]': 156, '[O]': 157, '[P]': 158, '[F]': 159, '[I]': 160, '[B]': 161}
    #mapping = {'<padding>': 0, '<start>': 1, '<end>': 2, '[#Branch1]': 3, '[#Branch2]': 4, '[=Branch1]': 5, '[=Branch2]': 6, '[Branch1]': 7, '[Branch2]': 8, '[-/Ring2]': 9, '[-\\Ring2]': 10, '[-/Ring1]': 11, '[-\\Ring1]': 12, '[=SiH2+1]': 13, '[B@@H1-1]': 14, '[/ClH1+1]': 15, '[=SiH4+2]': 16, '[\\ClH1+1]': 17, '[P@@H1+1]': 18, '[=SiH1-1]': 19, '[\\SiH2+1]': 20, '[/SiH2+1]': 21, '[#SiH2+1]': 22, '[N@@H1+1]': 23, '[=SiH3+1]': 24, '[/SiH4+1]': 25, '[Branch3]': 26, '[SiH2+1]': 27, '[=Ring1]': 28, '[=Ring2]': 29, '[/C@@H1]': 30, '[\\C@@H1]': 31, '[=NH1+1]': 32, '[=SH1+1]': 33, '[=PH1+1]': 34, '[=NH2+1]': 35, '[=OH1+1]': 36, '[=PH2+1]': 37, '[/NH1+1]': 38, '[/NH3+1]': 39, '[\\NH2+1]': 40, '[SiH8+4]': 41, '[=CH1-1]': 42, '[\\NH1+1]': 43, '[ClH1+1]': 44, '[#Ring1]': 45, '[\\OH2+1]': 46, '[SiH1-1]': 47, '[#Ring2]': 48, '[SiH3+1]': 49, '[\\SH2+1]': 50, '[#NH1+1]': 51, '[/NH2+1]': 52, '[\\PH1+1]': 53, '[AlH2+1]': 54, '[BiH4-1]': 55, '[\\NH3+1]': 56, '[/SH2+1]': 57, '[\\CH1+1]': 58, '[\\CH2-1]': 59, '[\\IH1+1]': 60, '[\\NH1-1]': 61, '[/CH1+1]': 62, '[InH2+1]': 63, '[TlH2+1]': 64, '[/NH1-1]': 65, '[SiH4+2]': 66, '[/BH1-1]': 67, '[/CH2-1]': 68, '[/CH1-1]': 69, '[=SH1-1]': 70, '[SiH5+1]': 71, '[AsH3+1]': 72, '[SiH2-1]': 73, '[ClH1+2]': 74, '[P@H1+1]': 75, '[AlH2-1]': 76, '[TeH1+1]': 77, '[SiH6+3]': 78, '[SbH1+1]': 79, '[Si@@H1]': 80, '[AlH3-1]': 81, '[AsH6+3]': 82, '[=BH1-1]': 83, '[SeH1-1]': 84, '[\\CH1-1]': 85, '[=CH1+1]': 86, '[B@H1-1]': 87, '[SiH4+1]': 88, '[/OH2+1]': 89, '[#SH1-1]': 90, '[#PH1+1]': 91, '[\\PH2+1]': 92, '[SiH3-1]': 93, '[SnH3-1]': 94, '[\\N@@+1]': 95, '[TeH6+4]': 96, '[=BH2-1]': 97, '[/BH2-1]': 98, '[/OH1+1]': 99, '[AsH2+1]': 100, '[SeH3+1]': 101, '[ClH2+1]': 102, '[AlH1+2]': 103, '[SeH6+4]': 104, '[AlH1-1]': 105, '[AlH4-1]': 106, '[AsH8+5]': 107, '[/PH1+1]': 108, '[SeH1+1]': 109, '[\\B@@-1]': 110, '[\\BH3-1]': 111, '[SnH1+1]': 112, '[\\PH1-1]': 113, '[GaH4-1]': 114, '[\\SH1+1]': 115, '[AsH1+1]': 116, '[/CH2+1]': 117, '[\\CH2+1]': 118, '[\\IH1-1]': 119, '[SeH8+6]': 120, '[/N@@+1]': 121, '[SnH2-1]': 122, '[SiH1+1]': 123, '[TeH2+1]': 124, '[InH4-1]': 125, '[/SH1+1]': 126, '[\\Si@H1]': 127, '[AlH1+1]': 128, '[\\OH1+1]': 129, '[Se@@H1]': 130, '[\\BH2-1]': 131, '[SeH2+1]': 132, '[/IH1-1]': 133, '[/PH1-1]': 134, '[N@H1+1]': 135, '[SbH2+1]': 136, '[/PH3+1]': 137, '[SnH1+2]': 138, '[ClH2+2]': 139, '[AlH6-3]': 140, '[AsH3-1]': 141, '[AsH4+1]': 142, '[TeH3+1]': 143, '[=P@@H1]': 144, '[LiH2-1]': 145, '[\\BH1-1]': 146, '[/B@@-1]': 147, '[/PH2+1]': 148, '[#BH1-1]': 149, '[Ge@@H1]': 150, '[\\PH3+1]': 151, '[/IH1+1]': 152, '[Ring1]': 153, '[Ring2]': 154, '[C@@H1]': 155, '[PH1+1]': 156, '[NH1+1]': 157, '[CH2-1]': 158, '[/C@H1]': 159, '[NH2+1]': 160, '[CH1-1]': 161, '[BH3-1]': 162, '[\\C@H1]': 163, '[OH1+1]': 164, '[OH2+1]': 165, '[SH2+1]': 166, '[NH1-1]': 167, '[PH3+1]': 168, '[CH1+1]': 169, '[N@@+1]': 170, '[NH3+1]': 171, '[BH1-1]': 172, '[=AsH1]': 173, '[SH1-1]': 174, '[SH1+1]': 175, '[=Zr+2]': 176, '[CH2+1]': 177, '[CH3-1]': 178, '[=SiH1]': 179, '[=Mo+4]': 180, '[=SiH2]': 181, '[PH2+1]': 182, '[=Mo+2]': 183, '[BH2-1]': 184, '[SH3+1]': 185, '[=Bi+1]': 186, '[PH1-1]': 187, '[BH4-1]': 188, '[=Fe+1]': 189, '[=SeH1]': 190, '[=Se+1]': 191, '[=AsH2]': 192, '[=SeH2]': 193, '[IH1+1]': 194, '[Si@H1]': 195, '[B@@-1]': 196, '[NH4+1]': 197, '[/B@-1]': 198, '[IH2-1]': 199, '[/SiH1]': 200, '[IH1-1]': 201, '[OH3+1]': 202, '[/GeH1]': 203, '[/SnH1]': 204, '[OH1-1]': 205, '[=Ti+2]': 206, '[=Ru+1]': 207, '[NH2-1]': 208, '[PH4+1]': 209, '[/Al-1]': 210, '[=Tc+2]': 211, '[PH2-1]': 212, '[=Os+2]': 213, '[#Mo+1]': 214, '[=Si-1]': 215, '[S@@+1]': 216, '[P@@+1]': 217, '[=Tc+5]': 218, '[=Sb+1]': 219, '[=AlH1]': 220, '[#SiH1]': 221, '[\\XeH1]': 222, '[\\Sn+1]': 223, '[=Hf+2]': 224, '[/Si@@]': 225, '[/SiH2]': 226, '[\\AsH2]': 227, '[\\TeH1]': 228, '[\\Si-1]': 229, '[=Tc+1]': 230, '[=CoH1]': 231, '[=Th+2]': 232, '[=TiH1]': 233, '[=GeH1]': 234, '[/Sn+1]': 235, '[/Al+1]': 236, '[/SiH3]': 237, '[=Si+1]': 238, '[CH3+1]': 239, '[=Ti+1]': 240, '[\\SeH1]': 241, '[=GaH1]': 242, '[/Se-1]': 243, '[=TeH1]': 244, '[=Al-1]': 245, '[/SnH3]': 246, '[#Ta+1]': 247, '[\\SiH3]': 248, '[\\Se+1]': 249, '[/Si-1]': 250, '[\\BiH1]': 251, '[/AlH2]': 252, '[#Ti+1]': 253, '[=AsH3]': 254, '[=GeH2]': 255, '[\\GeH1]': 256, '[\\N@+1]': 257, '[#GeH1]': 258, '[=InH1]': 259, '[/Al+2]': 260, '[=SnH2]': 261, '[P@@H1]': 262, '[Se@+1]': 263, '[=Tc+4]': 264, '[=SnH1]': 265, '[=BiH1]': 266, '[/TeH1]': 267, '[#Si-1]': 268, '[\\TlH2]': 269, '[\\AsH1]': 270, '[=SbH1]': 271, '[\\As+1]': 272, '[\\GeH3]': 273, '[/Sn+3]': 274, '[IH2+1]': 275, '[IH4-1]': 276, '[\\SnH1]': 277, '[\\GaH2]': 278, '[\\SiH2]': 279, '[/SeH1]': 280, '[=SbH2]': 281, '[\\Se-1]': 282, '[=TeH2]': 283, '[\\GeH2]': 284, '[#Zr+1]': 285, '[/TlH2]': 286, '[#Tc+1]': 287, '[\\SiH1]': 288, '[=RuH2]': 289, '[/Se+1]': 290, '[\\B@-1]': 291, '[/AsH2]': 292, '[/Hg+1]': 293, '[/Te+1]': 294, '[=SbH3]': 295, '[IH3-1]': 296, '[#AsH1]': 297, '[\\SbH1]': 298, '[Ge@H1]': 299, '[#Hf+1]': 300, '[#Os-2]': 301, '[=PbH2]': 302, '[\\Hg+1]': 303, '[=Tc+3]': 304, '[=Pr+1]': 305, '[\\AlH1]': 306, '[#PbH1]': 307, '[=TlH1]': 308, '[#As+1]': 309, '[=MnH1]': 310, '[/TlH1]': 311, '[/As+1]': 312, '[=MoH3]': 313, '[=Mn-1]': 314, '[BH2+1]': 315, '[PH1-2]': 316, '[#SeH1]': 317, '[#Os+2]': 318, '[#Fe+1]': 319, '[\\Al+1]': 320, '[#Ir+1]': 321, '[=IrH1]': 322, '[/Sn+2]': 323, '[/Ge@@]': 324, '[/N@+1]': 325, '[/AlH1]': 326, '[/AsH1]': 327, '[\\Si@@]': 328, '[\\AlH2]': 329, '[=P@H1]': 330, '[/XeH1]': 331, '[\\Sn+2]': 332, '[C@H1]': 333, '[=N+1]': 334, '[#N+1]': 335, '[=N-1]': 336, '[=P+1]': 337, '[=S@@]': 338, '[=C-1]': 339, '[=C+1]': 340, '[Sn+1]': 341, '[\\O-1]': 342, '[\\NH1]': 343, '[/O-1]': 344, '[Se+1]': 345, '[/N+1]': 346, '[N@+1]': 347, '[\\N-1]': 348, '[SiH1]': 349, '[GeH3]': 350, '[\\N+1]': 351, '[Th+2]': 352, '[/C-1]': 353, '[Ba+2]': 354, '[SiH2]': 355, '[=O+1]': 356, '[/O+1]': 357, '[#C-1]': 358, '[Al+3]': 359, '[/S-1]': 360, '[/C+1]': 361, '[Cl+3]': 362, '[/C@@]': 363, '[Al+1]': 364, '[Si-1]': 365, '[/P+1]': 366, '[\\S-1]': 367, '[AsH1]': 368, '[Fe+2]': 369, '[/N-1]': 370, '[Ga-1]': 371, '[\\C@@]': 372, '[Ca+2]': 373, '[Zn+1]': 374, '[=S-1]': 375, '[SeH1]': 376, '[Si@@]': 377, '[SbH3]': 378, '[SiH3]': 379, '[\\S@@]': 380, '[Ni+3]': 381, '[Ag+1]': 382, '[In+3]': 383, '[SbH1]': 384, '[SiH4]': 385, '[/CH0]': 386, '[=CH0]': 387, '[Se-1]': 388, '[Bi+3]': 389, '[#W+1]': 390, '[Sc+3]': 391, '[Cu+1]': 392, '[Zr+2]': 393, '[AlH2]': 394, '[Tl+3]': 395, '[=P-1]': 396, '[Co+2]': 397, '[=P@@]': 398, '[Cs+1]': 399, '[/NH1]': 400, '[Al-1]': 401, '[Al+2]': 402, '[AlH1]': 403, '[=S+1]': 404, '[=SH1]': 405, '[SnH2]': 406, '[SnH3]': 407, '[Cu+2]': 408, '[Sn+2]': 409, '[Nb+5]': 410, '[Pt-2]': 411, '[Rh+2]': 412, '[Cr+4]': 413, '[TlH2]': 414, '[\\BH0]': 415, '[/P@@]': 416, '[Cl+2]': 417, '[As+1]': 418, '[Zr-2]': 419, '[AsH2]': 420, '[Mn+3]': 421, '[Hf+2]': 422, '[GeH1]': 423, '[Hf+4]': 424, '[BiH2]': 425, '[Be+2]': 426, '[#S+1]': 427, '[GeH2]': 428, '[Cl+1]': 429, '[GaH3]': 430, '[Rb+1]': 431, '[/CH1]': 432, '[HgH1]': 433, '[As-1]': 434, '[Ce+3]': 435, '[Sb+1]': 436, '[Cd+2]': 437, '[#O+1]': 438, '[Ge@@]': 439, '[Fe+3]': 440, '[Co+3]': 441, '[Br+2]': 442, '[Ir+3]': 443, '[AlH3]': 444, '[Pt+4]': 445, '[Zr+4]': 446, '[#S-1]': 447, '[Fe+4]': 448, '[PoH1]': 449, '[Co+1]': 450, '[Se-2]': 451, '[AsH3]': 452, '[Hg-2]': 453, '[\\P+1]': 454, '[Mn+2]': 455, '[Os+4]': 456, '[Gd+3]': 457, '[SnH1]': 458, '[=PH1]': 459, '[Sr+2]': 460, '[\\C-1]': 461, '[Ti+2]': 462, '[Cr+3]': 463, '[PbH1]': 464, '[Ru+3]': 465, '[\\CH1]': 466, '[Te+1]': 467, '[Fe+1]': 468, '[#P+1]': 469, '[Pr+3]': 470, '[Eu+3]': 471, '[Rh+3]': 472, '[Na+1]': 473, '[\\CH0]': 474, '[Sn+3]': 475, '[GeH4]': 476, '[BiH1]': 477, '[/B-1]': 478, '[Mo+4]': 479, '[Hg+1]': 480, '[Au+3]': 481, '[/S+1]': 482, '[Pt+2]': 483, '[Pd+2]': 484, '[\\P@@]': 485, '[Pd+1]': 486, '[SbH2]': 487, '[=B-1]': 488, '[La+3]': 489, '[Zn+2]': 490, '[Mo+3]': 491, '[Er+3]': 492, '[/I-1]': 493, '[XeH1]': 494, '[=W-1]': 495, '[\\I+1]': 496, '[=BH0]': 497, '[Ge+4]': 498, '[Tm+3]': 499, '[PbH2]': 500, '[Ti+4]': 501, '[Mg+1]': 502, '[=NH0]': 503, '[=CH1]': 504, '[Ni+2]': 505, '[Tc+4]': 506, '[\\B-1]': 507, '[B@-1]': 508, '[TeH1]': 509, '[Yb+2]': 510, '[Zr-1]': 511, '[Nb-1]': 512, '[Au+1]': 513, '[In-1]': 514, '[Nd+3]': 515, '[Bi+2]': 516, '[#CH0]': 517, '[/S@@]': 518, '[Sn+4]': 519, '[Pb+2]': 520, '[Ta+2]': 521, '[Ru+2]': 522, '[Ta+5]': 523, '[Cr+6]': 524, '[=YH1]': 525, '[Dy+3]': 526, '[/BH0]': 527, '[Fe-2]': 528, '[Eu+2]': 529, '[Fe-1]': 530, '[PbH3]': 531, '[Ga+3]': 532, '[Cu-1]': 533, '[Tb+3]': 534, '[Ru+1]': 535, '[As@@]': 536, '[\\S+1]': 537, '[P@+1]': 538, '[Re-1]': 539, '[Hg+2]': 540, '[Sb-1]': 541, '[GaH1]': 542, '[SeH2]': 543, '[Cr+2]': 544, '[Nb+2]': 545, '[Yb+3]': 546, '[/OH0]': 547, '[GaH2]': 548, '[Ru-2]': 549, '[/I+1]': 550, '[InH1]': 551, '[Ir-3]': 552, '[Sb+3]': 553, '[\\C+1]': 554, '[\\CH2]': 555, '[Lu+3]': 556, '[TeH2]': 557, '[Br-1]': 558, '[Co-2]': 559, '[Te@@]': 560, '[Ni-1]': 561, '[ClH0]': 562, '[AuH1]': 563, '[Si+1]': 564, '[/NH0]': 565, '[Ti+1]': 566, '[Ti+3]': 567, '[Ce+4]': 568, '[Mg+2]': 569, '[Cu-2]': 570, '[Br+1]': 571, '[Si+2]': 572, '[/SH0]': 573, '[\\I-1]': 574, '[Mn+1]': 575, '[Mo+2]': 576, '[NiH2]': 577, '[Pt-1]': 578, '[Cr+1]': 579, '[BiH3]': 580, '[Ir+2]': 581, '[=V+2]': 582, '[Ti-1]': 583, '[Ru+6]': 584, '[InH2]': 585, '[Ag-1]': 586, '[Ir-2]': 587, '[Al-3]': 588, '[Li+1]': 589, '[Pd-2]': 590, '[OsH1]': 591, '[\\P-1]': 592, '[Ru+4]': 593, '[InH3]': 594, '[Ir+1]': 595, '[Cl-1]': 596, '[#V+1]': 597, '[Os-2]': 598, '[Os+8]': 599, '[Sm+3]': 600, '[=PH3]': 601, '[Os+2]': 602, '[Nb+3]': 603, '[Al-2]': 604, '[=U+2]': 605, '[Bi+1]': 606, '[Sn-1]': 607, '[Os+5]': 608, '[Os+1]': 609, '[Pt+1]': 610, '[Fe+6]': 611, '[Br+3]': 612, '[Pd-1]': 613, '[Ho+3]': 614, '[Th+4]': 615, '[Co-1]': 616, '[Cd-2]': 617, '[=UH1]': 618, '[=SH2]': 619, '[CuH2]': 620, '[Tb+4]': 621, '[/SH1]': 622, '[Au-1]': 623, '[\\NH0]': 624, '[Be+1]': 625, '[#C+1]': 626, '[/P-1]': 627, '[/CH2]': 628, '[Tc+5]': 629, '[ThH1]': 630, '[P@H1]': 631, '[=WH1]': 632, '[Rh+1]': 633, '[Tc+6]': 634, '[S@+1]': 635, '[SbH4]': 636, '[AtH1]': 637, '[=SH0]': 638, '[Zr+3]': 639, '[Re-2]': 640, '[Tc+7]': 641, '[Ru-1]': 642, '[Ru+5]': 643, '[Cr+5]': 644, '[\\OH0]': 645, '[Zn-1]': 646, '[RuH3]': 647, '[Bi-1]': 648, '[Fe-4]': 649, '[Ru+8]': 650, '[\\O+1]': 651, '[=VH1]': 652, '[PtH2]': 653, '[Rh-3]': 654, '[=PH0]': 655, '[Ni-2]': 656, '[Gd+2]': 657, '[BrH0]': 658, '[=PH2]': 659, '[Ni+1]': 660, '[CuH1]': 661, '[/PH0]': 662, '[Mo+1]': 663, '[SbH5]': 664, '[Hg-1]': 665, '[TlH1]': 666, '[#B-1]': 667, '[Ta-1]': 668, '[Os+7]': 669, '[Mn-2]': 670, '[Cd-1]': 671, '[Se@@]': 672, '[Ca+1]': 673, '[Sb+5]': 674, '[Rh-1]': 675, '[TeH3]': 676, '[\\SH0]': 677, '[ThH2]': 678, '[TeH4]': 679, '[Si+3]': 680, '[CoH2]': 681, '[Cr-1]': 682, '[RuH1]': 683, '[/PH1]': 684, '[ReH2]': 685, '[Fe+5]': 686, '[RhH1]': 687, '[FeH2]': 688, '[Ti-2]': 689, '[PtH1]': 690, '[Ba+1]': 691, '[PdH1]': 692, '[#W-1]': 693, '[Rh-2]': 694, '[Co-3]': 695, '[\\Si@]': 696, '[PtH3]': 697, '[/P-2]': 698, '[SnH4]': 699, '[Os-1]': 700, '[=SH4]': 701, '[Zn-2]': 702, '[Cr-2]': 703, '[ZnH1]': 704, '[MoH2]': 705, '[PoH2]': 706, '[OsH4]': 707, '[AgH1]': 708, '[#PH2]': 709, '[Fe-3]': 710, '[AsH5]': 711, '[NiH1]': 712, '[\\BH1]': 713, '[Nb-2]': 714, '[PbH4]': 715, '[Mo-2]': 716, '[ZrH1]': 717, '[#SH1]': 718, '[Os+6]': 719, '[TlH3]': 720, '[RuH4]': 721, '[Ru-3]': 722, '[ReH4]': 723, '[\\PH0]': 724, '[ReH1]': 725, '[\\PH1]': 726, '[Bi-2]': 727, '[=VH2]': 728, '[BiH5]': 729, '[IrH3]': 730, '[/BH1]': 731, '[XeH2]': 732, '[IrH4]': 733, '[RuH2]': 734, '[GdH2]': 735, '[Ni-3]': 736, '[AsH4]': 737, '[Tc+2]': 738, '[/Si@]': 739, '[Tc+1]': 740, '[CoH1]': 741, '[Tc+3]': 742, '[\\P-2]': 743, '[Pr+1]': 744, '[Ta+1]': 745, '[MoH3]': 746, '[IrH1]': 747, '[Po@@]': 748, '[Sn@@]': 749, '[N+1]': 750, '[O-1]': 751, '[NH1]': 752, '[\\Br]': 753, '[C-1]': 754, '[C@@]': 755, '[P+1]': 756, '[S-1]': 757, '[N-1]': 758, '[S+1]': 759, '[BH0]': 760, '[CH1]': 761, '[=Sn]': 762, '[CH0]': 763, '[B-1]': 764, '[S@@]': 765, '[=Nb]': 766, '[O+1]': 767, '[P@@]': 768, '[/Br]': 769, '[/Cl]': 770, '[PH1]': 771, '[C+1]': 772, '[\\Cl]': 773, '[OH0]': 774, '[=S@]': 775, '[\\Se]': 776, '[=Si]': 777, '[I-1]': 778, '[NH0]': 779, '[/Si]': 780, '[\\P@]': 781, '[/C@]': 782, '[=Se]': 783, '[=Ti]': 784, '[CH2]': 785, '[=Co]': 786, '[\\C@]': 787, '[I+1]': 788, '[P-1]': 789, '[=Ni]': 790, '[=Fe]': 791, '[=Ru]': 792, '[=Mo]': 793, '[=Cr]': 794, '[=Te]': 795, '[=As]': 796, '[=Zr]': 797, '[=Hg]': 798, '[=Bi]': 799, '[BH1]': 800, '[=Tc]': 801, '[=Al]': 802, '[SH0]': 803, '[/Se]': 804, '[=Rh]': 805, '[U+4]': 806, '[\\Sn]': 807, '[=Pt]': 808, '[=Mn]': 809, '[=Ta]': 810, '[=Re]': 811, '[=Ge]': 812, '[H+1]': 813, '[=Os]': 814, '[V+2]': 815, '[=Sb]': 816, '[F-1]': 817, '[Si@]': 818, '[=P@]': 819, '[H-1]': 820, '[\\Si]': 821, '[=Cu]': 822, '[\\Ge]': 823, '[=Ba]': 824, '[I+2]': 825, '[/Te]': 826, '[=Zn]': 827, '[#Mo]': 828, '[=Au]': 829, '[#Si]': 830, '[=Pd]': 831, '[=Ga]': 832, '[/S@]': 833, '[=Ca]': 834, '[/P@]': 835, '[O-2]': 836, '[/Ge]': 837, '[UH1]': 838, '[PH0]': 839, '[P-2]': 840, '[#Ge]': 841, '[/Sn]': 842, '[#Ru]': 843, '[=In]': 844, '[=Pr]': 845, '[\\Al]': 846, '[S-2]': 847, '[=Th]': 848, '[\\S@]': 849, '[/As]': 850, '[Y+3]': 851, '[=Ag]': 852, '[#Eu]': 853, '[#Yb]': 854, '[/Al]': 855, '[\\Te]': 856, '[=Hf]': 857, '[\\As]': 858, '[K+1]': 859, '[As@]': 860, '[\\Ga]': 861, '[/Ga]': 862, '[=Yb]': 863, '[#Os]': 864, '[BH2]': 865, '[#Mn]': 866, '[SH1]': 867, '[#Ni]': 868, '[#Cr]': 869, '[SH2]': 870, '[#Nb]': 871, '[PH2]': 872, '[#Co]': 873, '[#Fe]': 874, '[V+4]': 875, '[\\Hg]': 876, '[=Pb]': 877, '[#Re]': 878, '[#Al]': 879, '[=Tb]': 880, '[Ge@]': 881, '[=Ir]': 882, '[=Eu]': 883, '[#Lu]': 884, '[N@@]': 885, '[#Se]': 886, '[U+2]': 887, '[W+2]': 888, '[=Mg]': 889, '[/Ru]': 890, '[/Os]': 891, '[CH3]': 892, '[#As]': 893, '[=Sr]': 894, '[#Nd]': 895, '[=Tm]': 896, '[/Hg]': 897, '[#Sb]': 898, '[=Ce]': 899, '[=Xe]': 900, '[#Sc]': 901, '[#Ho]': 902, '[VH1]': 903, '[I+3]': 904, '[OH1]': 905, '[P-3]': 906, '[SH3]': 907, '[#Tb]': 908, '[#Ta]': 909, '[SH4]': 910, '[=Tl]': 911, '[PH4]': 912, '[/Ni]': 913, '[/Bi]': 914, '[U+3]': 915, '[=Cd]': 916, '[#Sm]': 917, '[WH2]': 918, '[/Pb]': 919, '[Te@]': 920, '[WH3]': 921, '[#Zr]': 922, '[B+1]': 923, '[\\In]': 924, '[\\Pb]': 925, '[#Sn]': 926, '[=Er]': 927, '[=La]': 928, '[WH1]': 929, '[UH2]': 930, '[/Sb]': 931, '[#In]': 932, '[\\Sb]': 933, '[IH0]': 934, '[NH2]': 935, '[=Nd]': 936, '[#La]': 937, '[FH0]': 938, '[PH3]': 939, '[#Tl]': 940, '[#Ce]': 941, '[VH2]': 942, '[#Dy]': 943, '[#Er]': 944, '[#Th]': 945, '[#Ti]': 946, '[=Sc]': 947, '[VH3]': 948, '[#Gd]': 949, '[=Be]': 950, '[/At]': 951, '[#Ga]': 952, '[#Te]': 953, '[YH3]': 954, '[#Bi]': 955, '[#Pd]': 956, '[WH4]': 957, '[=Sm]': 958, '[#Pr]': 959, '[/In]': 960, '[#Tm]': 961, '[VH4]': 962, '[=Lu]': 963, '[#Tc]': 964, '[YH2]': 965, '[\\Bi]': 966, '[UH3]': 967, '[=Gd]': 968, '[W+1]': 969, '[/Ta]': 970, '[/Po]': 971, '[#Pb]': 972, '[=Dy]': 973, '[Po@]': 974, '[/Rh]': 975, '[Sn@]': 976, '[=Ho]': 977, '[W-1]': 978, '[Se@]': 979, '[/Cr]': 980, '[/Zr]': 981, '[/Ir]': 982, '[/Nb]': 983, '[YH1]': 984, '[/Lu]': 985, '[/Au]': 986, '[Si]': 987, '[=N]': 988, '[=C]': 989, '[=O]': 990, '[/C]': 991, '[\\O]': 992, '[Cl]': 993, '[\\C]': 994, '[#C]': 995, '[/N]': 996, '[\\S]': 997, '[Br]': 998, '[Sn]': 999, '[#N]': 1000, '[\\N]': 1001, '[C@]': 1002, '[=S]': 1003, '[#P]': 1004, '[Se]': 1005, '[=P]': 1006, '[/O]': 1007, '[Al]': 1008, '[Ge]': 1009, '[In]': 1010, '[Pr]': 1011, '[/S]': 1012, '[=B]': 1013, '[Mn]': 1014, '[P@]': 1015, '[=V]': 1016, '[/P]': 1017, '[\\F]': 1018, '[As]': 1019, '[Bi]': 1020, '[=W]': 1021, '[/I]': 1022, '[S@]': 1023, '[Ni]': 1024, '[/B]': 1025, '[Sb]': 1026, '[Ag]': 1027, '[Pb]': 1028, '[Hg]': 1029, '[#S]': 1030, '[/F]': 1031, '[\\I]': 1032, '[Te]': 1033, '[Co]': 1034, '[Zn]': 1035, '[Ga]': 1036, '[Gd]': 1037, '[Ti]': 1038, '[Tl]': 1039, '[Ar]': 1040, '[\\B]': 1041, '[Pt]': 1042, '[Cd]': 1043, '[Th]': 1044, '[Cr]': 1045, '[Po]': 1046, '[\\H]': 1047, '[Mo]': 1048, '[\\P]': 1049, '[Fe]': 1050, '[Na]': 1051, '[Lu]': 1052, '[Sr]': 1053, '[Zr]': 1054, '[Be]': 1055, '[Ce]': 1056, '[At]': 1057, '[Cu]': 1058, '[Ta]': 1059, '[Ru]': 1060, '[=U]': 1061, '[Tb]': 1062, '[Au]': 1063, '[Hf]': 1064, '[Rh]': 1065, '[#W]': 1066, '[Tc]': 1067, '[Os]': 1068, '[=Y]': 1069, '[Re]': 1070, '[Rb]': 1071, '[Nd]': 1072, '[#U]': 1073, '[Xe]': 1074, '[Ir]': 1075, '[Eu]': 1076, '[Cs]': 1077, '[Ca]': 1078, '[Ba]': 1079, '[Ac]': 1080, '[Dy]': 1081, '[Ho]': 1082, '[Pa]': 1083, '[Sc]': 1084, '[Pd]': 1085, '[/H]': 1086, '[Nb]': 1087, '[Pm]': 1088, '[Er]': 1089, '[#V]': 1090, '[Mg]': 1091, '[La]': 1092, '[#Y]': 1093, '[Yb]': 1094, '[Tm]': 1095, '[Li]': 1096, '[Ra]': 1097, '[Kr]': 1098, '[He]': 1099, '[Sm]': 1100, '[N@]': 1101, '[/W]': 1102, '[Rn]': 1103, '[#B]': 1104, '[Ne]': 1105, '[/Y]': 1106, '[/V]': 1107, '[Fr]': 1108, '[C]': 1109, '[O]': 1110, '[N]': 1111, '[P]': 1112, '[S]': 1113, '[F]': 1114, '[I]': 1115, '[B]': 1116, '[H]': 1117, '[Y]': 1118, '[U]': 1119, '[W]': 1120, '[V]': 1121, '[K]': 1122}

    predict = []
    true = []
    dec_output = []
    rate = []
    inputs = []
    for i in range(P_ten.shape[0]):
        key = []
        key2 = []
        key4 = []
        key22 = []
        input2  = P_ten[i]
        input3  = P_dec[i]
        # テンソル内の各行に対して最大要素の値を取得し、対応表からキーを取得する
        for row in input3:
            if torch.sum(row) == 0:
                continue
            max_value = torch.max(row)
            max_index = (row == max_value).nonzero(as_tuple=True)[0].item()  # 最大要素のインデックスを取得
            if max_index == 2:
                break
            for k, v in mapping.items():
                if v == max_index:            
                    key4.append(k)
                    break
        for row in input2:
            for k, v in mapping.items():
                if v == row:
                    key.append(k)
                    break
        result4 = "".join(key4)
        dec_output.append(result4)

        def remove_after_end(lst):
            if "<end>" in lst:
                end_index = lst.index("<end>")
                return lst[:end_index]
            return lst

        # <end>以降の要素を削除
        key3 = remove_after_end(key)
        to_remove = {"<padding>", "<start>", "<end>"}
        key_del = [item for item in key3 if item not in to_remove]

        result = "".join(key_del)
        predict.append(result)

        data_list = hoge[i]
        data_list.pop()
        data_list.pop(0)
        for row in data_list:
            for k, v in mapping.items():
                if v == row:
                    key2.append(k)
                    break
        result2 = "".join(key2)
        true.append(result2)
        data_list2 = hoge2[i]
        data_list2.pop()
        data_list2.pop(0)
        for row in data_list2:
            for k, v in mapping.items():
                if v == row:
                    key22.append(k)
                    break
        result22 = "".join(key22)
        inputs.append(result22)
        if result == result2:
            rate.append(True)
        else:
            rate.append(False)
    # CSVファイルへの保存
    with open(result_d.dirname+"/"+name+'.csv', 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["input",'predict', 'true','dec_output','rate'])  # ヘッダーを書き込む
        writer.writerows(zip(inputs, predict, true, dec_output, rate))  # データを書き込む
    
    os.remove(result_d.dirname + "/accumulates/forced/0.npy")
    os.remove(result_d.dirname + "/accumulates/dec_output/0.npy")

if __name__ == '__main__':
    #ADME = ["2_PAMPA_NCATS","1_Coca2_Wang","6_Lipophilicity_AstraZeneca","8_HydrationFreeEnergy_FreeSolv","10_PPBR_AZ","3_HIA_Hou","4_Pgp_Broccatelli","5_Bioavailability_Ma","9_BBB_Martins","12_CYP2C19_Veith","13_CYP2D6_Veith","14_CYP3A4_Veith","15_CYP1A2_Veith","16_CYP2C9_Veith","17_CYP2C9_Substrate_CarbonMangels","18_CYP2D6_Substrate_CarbonMangels","19_CYP3A4_Substrate_CarbonMangels","11_VDss_Lombardo","20_Half_Life_Obach","21_Clearance_Hepatocyte_AZ","22_Clearance_Microsome_AZ"]
    #ADME = ["12_CYP2C19_Veith","13_CYP2D6_Veith","14_CYP3A4_Veith","15_CYP1A2_Veith","16_CYP2C9_Veith"]
    
    ADME = ['bace','BBBP','clintox',"HIV","Lipophilicity","qm8","SAMPL","sider","tox21","toxcast_data"]
    Tox = ['1_LD50_Zhu', '2_hERG', '4_hERG_Karim', '5_AMES', '6_DILI', '7_Skin Reaction', '11_ClinTox'] 
    #list_B = ["n_1_","n_2_","n_3_","p_1_","p_2_","p_3_","r_1_","r_2_","r_3_"]
    #list_A = ["All_normal_base_200000", "All_normal_base_2_200000", "All_normal_base_3_200000", "AllPubchem_base_processed_200000", "processed_2_200000", "processed_3_200000", "AllPubchem_base_reset_200000","reset_2_200000","reset_3_200000"]
    list_B = ["Standard"]
    list_A = ["All_normal_base_3_200000"]
    
    for model, mm in zip(list_A, list_B) :
        for name in ADME :
            config = load_config2("", default_configs=['config'])
            config = subs_vars(config, {"$studyname": "AllPubchem_Mol_n_3_no_"+name})
            config = subs_vars(config, {"$DATA_DIR": "/workspace/Transformers_VAE_ex/Molecule_non/"+name+".pkl"})
            config = subs_vars(config, {"$DATA_DIr_2": "/workspace/Transformers_VAE_ex/Molecule_canon/"+name+".pkl"})
            config = subs_vars(config, {"$model_DIR": "/workspace/model_pre/"+model})
            main(config)
            main2(name, config)