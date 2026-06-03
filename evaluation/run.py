"""
Usage:
    run.py [options]
    run.py [options]

Options:
  --max_step=<int>                                   max step of question sequence [default: 50]
  --questions=<int>                                  num of question [default: 123]
  --batch_size=<int>                                 batch size [default: 64]
  --dataset=<string>                                 dataset [default: assist2009]
  --cuda=<string>                                    use GPU id [default: cuda:0]
  --model=<string>                                   model type[default: PGKT]
  --lr=<float>                                       learning rate [default: 0.001]
  --epochs=<int>                                     number of epochs [default: 200]
  --q_embed_dim=<int>                                dimension of question embedding [default: 50]
  --qa_embed_dim=<int>                               dimension of question-answer embedding [default: 100]
  --q_level=<int>                                    level of questions [default: 7]
  --s_level=<int>                                    level of students [default: 7]
  --memory_size=<int>                                size of memory [default: 100]
  --memory_key_state_dim=<int>                       dimension of memory key state [default: 50]
  --memory_value_state_dim=<int>                     dimension of memory value state [default: 100]
  --patience=<int>                                   patience for early stopping [default: 10]
  --process_feature_weight=<float>                   weight of process features [default: 1.0]
  --gumbel_tau=<float>                               temperature for gumbel-softmax [default: 0.0]
"""

# 2009 123
# 2017 102
# 2012
# saildata 291知识点 2856题目总量 8271作答记录
# xes 865
# kddcup 565 112?

import os
import numpy as np
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
from docopt import docopt
import logging
import random
from datetime import datetime
from torch.utils.tensorboard import SummaryWriter
import torch
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.dataloader import getLoader
from model.model import PGKT
import torch.optim as optim
from evaluation import eval

class EarlyStopping:
    def __init__(self, patience=10, verbose=False, path='checkpoint.pth.tar'):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_auc_max = -np.inf
        self.path = path

    def __call__(self, val_auc, model):
        score = val_auc
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_auc, model)
        elif score < self.best_score:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_auc, model)
            self.counter = 0

    def save_checkpoint(self, val_auc, model):
        if self.verbose:
            print(f'Validation AUC increased ({self.val_auc_max:.6f} --> {val_auc:.6f}). Saving model...')
        torch.save({'state_dict': model.state_dict()}, self.path)
        self.val_auc_max = val_auc


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    seed = 18
    set_seed(seed)
    args = docopt(__doc__)

    # 1. 提取所有参数
    questions = int(args['--questions'])
    max_step = int(args['--max_step'])
    batch_size = int(args['--batch_size'])
    dataset = args['--dataset']
    cuda = args['--cuda']
    model_type = args["--model"]
    lr = float(args["--lr"])
    epochs = int(args["--epochs"])
    q_embed_dim = int(args["--q_embed_dim"])
    qa_embed_dim = int(args["--qa_embed_dim"])
    q_level = int(args["--q_level"])
    s_level = int(args["--s_level"])
    memory_size = int(args["--memory_size"])
    memory_key_state_dim = int(args["--memory_key_state_dim"])
    memory_value_state_dim = int(args["--memory_value_state_dim"])
    patience = int(args["--patience"])
    process_feature_weight = float(args["--process_feature_weight"])
    gumbel_tau = float(args["--gumbel_tau"])

    # 2. 配置日志器
    logger = logging.getLogger('main')
    logger.setLevel(level=logging.DEBUG)

    cur = datetime.now().strftime("%Y-%m-%d-%H_%M_%S")
    file_name = f"{model_type}-{dataset}-{cur}-{seed}"

    if not os.path.exists('logs'): os.makedirs('logs')
    if not os.path.exists('checkpoint'): os.makedirs('checkpoint')

    handler = logging.FileHandler(f"logs/{file_name}_result.log")
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    param_divider = "=" * 60
    param_msg = (
        f"\n{param_divider}\n"
        f"                 START EXPERIMENT EXPERIMENT\n"
        f" Time: {cur}\n"
        f"{param_divider}\n"
        f" [Sensitivity Params]\n"
        f"  > Memory Size (记忆矩阵大小):       {memory_size}\n"
        f"  > Q Level (题目认知粒度):           {q_level}\n"
        f"  > S Level (学生认知粒度):           {s_level}\n"
        f"  > Process Feature Weight (过程行为权重): {process_feature_weight}\n"
        f"  > Gumbel Temperature (τ):          {gumbel_tau}\n"
        f"{param_divider}\n"
        f" [Base Configs]\n"
        f"  > Dataset:    {dataset} | Model: {model_type} | LR: {lr}\n"
        f"  > Batch Size: {batch_size} | Max Step: {max_step} | Epochs: {epochs}\n"
        f"  > Seed:       {seed} | CUDA: {cuda}\n"
        f"{param_divider}\n"
    )
    # 打印到控制台
    print(param_msg)
    # 记录到日志文件（不包含前缀的时间戳，让表格更整齐，单独用一条不带formatter的记录或者直接写入）
    logger.info(param_msg)

    # 4. 后续正常实验流程
    if torch.cuda.is_available():
        device = torch.device(cuda)
    else:
        device = torch.device('cpu')

    writer = SummaryWriter(log_dir='tb_logs/' + file_name)
    trainLoader, valiLoader, testLoader = getLoader(dataset, max_step, questions, batch_size, seed)

    model = PGKT(questions=questions,
                 batch_size=batch_size,
                 q_embed_dim=q_embed_dim,
                 qa_embed_dim=qa_embed_dim,
                 q_level=q_level,
                 s_level=s_level,
                 memory_size=memory_size,
                 memory_key_state_dim=memory_key_state_dim,
                 memory_value_state_dim=memory_value_state_dim,
                 device=device,
                 process_feature_weight=process_feature_weight,
                 gumbel_tau=gumbel_tau)
    model.to(device)
    model.init_params()
    model.init_embeddings()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    file_path = f'checkpoint/{file_name}.pth.tar'
    early_stopping = EarlyStopping(patience=patience, verbose=True, path=file_path)

    for epoch in range(epochs):
        print(f'\nepoch: {epoch + 1}')
        logger.info(f'epoch {epoch + 1}')

        model, optimizer = eval.train_epoch(epoch, writer, model, trainLoader, optimizer, args, device)
        acc, auc = eval.vali_epoch(epoch, writer, model, valiLoader, args, device)
        eval.test_epoch(epoch, writer, model, testLoader, args, device, ckpt=None)

        early_stopping(auc, model)
        if early_stopping.early_stop:
            print("Early stopping triggered!")
            logger.info("Early stopping triggered!")
            break

    print("\n--- Final Test on Best Model ---")
    eval.test_epoch(epochs + 1, writer, model, testLoader, args, device, ckpt=file_path)
    writer.close()

if __name__ == '__main__':
    main()