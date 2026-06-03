import logging
import os
import numpy as np
import itertools
import torch
from sklearn.model_selection import train_test_split
import torch.utils.data as Data

logger = logging.getLogger('main.eval')

def getLoader(dataset, max_step, length, batch_size, seed):
    print('loading %s data...' % dataset)
    logger.info('loading %s data...' % dataset)
    path_train = os.path.join('../dataset', dataset, '%s_train.txt' % dataset)
    # path_train = os.path.join('../dataset', dataset, 'try.txt')
    path_test = os.path.join('../dataset', dataset, '%s_test.txt' % dataset)
    train, vali = getData(path_train,
                          max_step,
                          length,
                          seed,
                          type='train')
    dtrain = torch.tensor(train.astype(int).tolist(), dtype=torch.long)
    dvali = torch.tensor(vali.astype(int).tolist(), dtype=torch.long)
    trainLoader = Data.DataLoader(dtrain, batch_size=batch_size, shuffle=True, drop_last=True,
                                  generator=torch.Generator().manual_seed(seed))
    valiLoader = Data.DataLoader(dvali, batch_size=batch_size, shuffle=False, drop_last=True,
                                 generator=torch.Generator().manual_seed(seed))
    test = getData(path_test,
                   max_step,
                   length,
                   seed,
                   type='test')
    dtest = torch.tensor(test.astype(int).tolist(), dtype=torch.long)
    testLoader = Data.DataLoader(dtest, batch_size=batch_size, shuffle=False, drop_last=True,
                                 generator=torch.Generator().manual_seed(seed))
    return trainLoader, valiLoader, testLoader


def getData(path, max_step, length, seed, type):
    datas = []
    with open(path, 'r') as file:
        for seq_len, ques, ans, attempt, ms_response, hint, first_action in itertools.zip_longest(*[file] * 7):
            seq_len = int(seq_len.strip().strip(','))
            ques = [int(q) for q in ques.strip().strip(',').split(',')]
            ans = [int(a) for a in ans.strip().strip(',').split(',')]
            attempt = [int(a) for a in attempt.strip().strip(',').split(',')]
            ms_response = [int(m) for m in ms_response.strip().strip(',').split(',')]
            hint = [int(h) for h in hint.strip().strip(',').split(',')]
            first_action = [int(f) for f in first_action.strip().strip(',').split(',')]
            
            slices = seq_len // max_step + (1 if seq_len % max_step > 0 else 0)
            for i in range(slices):
                data = np.zeros(shape=[max_step, 7])  # 0->question, 1->answer, 2->label, 3->attempt_count, 4->ms_first_response, 5->hint_count, 6->first_action
                if seq_len > 0:
                    if seq_len >= max_step:
                        steps = max_step
                    else:
                        steps = seq_len
                    for j in range(steps):
                        data[j][0] = ques[i * max_step + j] + 1  # question number + 1
                        data[j][2] = ans[i * max_step + j] + 1  # answer boolean + 1
                        if ans[i * max_step + j] == 1:
                            data[j][1] = ques[i * max_step + j] + 1
                        else:
                            data[j][1] = ques[i * max_step + j] + length + 1
                        # Add process evaluation data
                        data[j][3] = attempt[i * max_step + j]  # attempt_count
                        data[j][4] = ms_response[i * max_step + j]  # ms_first_response
                        data[j][5] = hint[i * max_step + j]  # hint_count
                        data[j][6] = first_action[i * max_step + j]  # first_action
                    
                    seq_len = seq_len - max_step
                datas.append(data.tolist())
        print('done: ' + str(np.array(datas).shape))
        logger.info('done: ' + str(np.array(datas).shape))
        dataset_array = np.array(datas)
    if type == 'train':
        trainData, valiData = train_test_split(dataset_array, test_size=0.2, random_state=seed)
        return np.array(trainData), np.array(valiData)

    if type == 'test':
        return np.array(dataset_array)