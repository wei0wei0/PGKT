import os
import torch
import tqdm
from sklearn import metrics
import logging

logger = logging.getLogger('main.eval')


def __load_model__(ckpt, args):
    '''
    ckpt: Path of the checkpoint
    return: Checkpoint dict
    '''
    if os.path.isfile(ckpt):
        checkpoint = torch.load(ckpt, map_location='cpu')
        print("Successfully loaded checkpoint '%s'" % ckpt)
        return checkpoint
    else:
        raise Exception("No checkpoint found at '%s'" % ckpt)


def train_epoch(epoch, writer, model, trainLoader, optimizer, args, device):
    model.train()
    model.to(device)
    running_loss = 0.0
    ground_truth = torch.tensor([], device=device)
    prediction = torch.tensor([], device=device)
    for batch in tqdm.tqdm(trainLoader, desc='Training:        ', mininterval=2):
        batch = batch.to(device)  # (64,50,7) ——> (64,50,7)
        datas = torch.chunk(batch, 7, 2)  # tuple: (64,50,1) * 7
        optimizer.zero_grad()

        process_features = (datas[3].squeeze(2), datas[4].squeeze(2), datas[5].squeeze(2), datas[6].squeeze(2))
        
        loss_all, p_train, lable_train = model(datas[0].squeeze(2), datas[1].squeeze(2), datas[2].squeeze(2), process_features)
        
        # prediction = torch.cat([prediction, p_train])
        # ground_truth = torch.cat([ground_truth, lable_train])

        prediction = torch.cat([prediction, p_train.detach()])
        ground_truth = torch.cat([ground_truth, lable_train.detach()])

        loss_all.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        optimizer.step()
        running_loss += loss_all

    ground_truth_np = ground_truth.cpu().detach().numpy()
    prediction_np = prediction.cpu().detach().numpy()

    fpr, tpr, thresholds = metrics.roc_curve(ground_truth_np, prediction_np)
    auc = metrics.auc(fpr, tpr)

    prediction_binary = torch.round(prediction).cpu().detach().numpy()

    f1 = metrics.f1_score(ground_truth_np, prediction_binary)
    recall = metrics.recall_score(ground_truth_np, prediction_binary)
    precision = metrics.precision_score(ground_truth_np, prediction_binary)
    accuracy = metrics.accuracy_score(ground_truth_np, prediction_binary)
    print(f'train_auc: {auc} f1: {f1} recall: {recall} precision: {precision} accuracy_score:{accuracy}')
    avg_loss = running_loss / len(trainLoader)
    print(f'Training Loss: {avg_loss:.4f}')
    writer.add_scalar('Training Loss', avg_loss, epoch)
    writer.add_scalar('Train_AUC', auc, epoch)
    writer.add_scalar('Train_Accuracy', accuracy, epoch)
    writer.add_scalar('Train_F1', f1, epoch)
    writer.add_scalar('Train_Precision', precision, epoch)
    logger.info('Loss: ' + str(avg_loss))
    logger.info('train_auc: ' + str(auc) + '  train_acc: ' + str(accuracy) + 'train_f1: ' + str(f1) + '  train_precision: ' + str(precision) + ' recall: ' + str(recall))

    return model, optimizer


def vali_epoch(epoch, writer, model, valiLoader, args, device, ckpt=None):
    model.eval()
    model.to(device)
    if ckpt is not None:
        checkpoint = __load_model__(ckpt)
        model.load_state_dict(checkpoint['state_dict'])

    ground_truth = torch.tensor([], device=device)
    prediction = torch.tensor([], device=device)

    with torch.no_grad():
        for batch in tqdm.tqdm(valiLoader, desc='Valdating:     ', mininterval=2):
            batch = batch.to(device)
            datas = torch.chunk(batch, 7, 2)

            process_features = (datas[3].squeeze(2), datas[4].squeeze(2), datas[5].squeeze(2), datas[6].squeeze(2))

            loss, p_vali, label_vali = model(datas[0].squeeze(2), datas[1].squeeze(2), datas[2].squeeze(2),
                                             process_features)

            prediction = torch.cat([prediction, p_vali.detach()])
            ground_truth = torch.cat([ground_truth, label_vali.detach()])

    ground_truth_np = ground_truth.cpu().detach().numpy()
    prediction_np = prediction.cpu().detach().numpy()

    fpr, tpr, thresholds = metrics.roc_curve(ground_truth_np, prediction_np)
    auc = metrics.auc(fpr, tpr)

    prediction_binary = torch.round(prediction).cpu().detach().numpy()

    f1 = metrics.f1_score(ground_truth_np, prediction_binary)
    recall = metrics.recall_score(ground_truth_np, prediction_binary)
    precision = metrics.precision_score(ground_truth_np, prediction_binary)
    acc = metrics.accuracy_score(ground_truth_np, prediction_binary)

    print(f'vali_auc: {auc} accuracy_score:{acc} f1: {f1} recall: {recall} precision: {precision}')
    writer.add_scalar('Vali_AUC', auc, epoch)
    writer.add_scalar('Vali_Accuracy', acc, epoch)
    writer.add_scalar('Vali_F1', f1, epoch)
    writer.add_scalar('Vali_Precision', precision, epoch)
    logger.info('vali_auc: ' + str(auc) + ' vali_acc: ' + str(acc) + 'vali_f1: ' + str(f1) + ' vali_precision: ' + str(
        precision) + ' recall: ' + str(recall))

    return acc, auc


def test_epoch(epoch, writer, model, testLoader, args, device, ckpt):
    model.eval()
    model.to(device)
    if ckpt is not None:
        checkpoint = __load_model__(ckpt, args)
        model.load_state_dict(checkpoint['state_dict'])
        logger.info("-----------------ckpt--------------------")
        print("-----------------ckpt--------------------")
    ground_truth = torch.tensor([], device=device)
    prediction = torch.tensor([], device=device)
    with torch.no_grad():
        for batch in tqdm.tqdm(testLoader, desc='Testing:     ', mininterval=2):
            batch = batch.to(device)
            datas = torch.chunk(batch, 7, 2)

            process_features = (datas[3].squeeze(2), datas[4].squeeze(2), datas[5].squeeze(2), datas[6].squeeze(2))

            loss, p_test, label_test = model(datas[0].squeeze(2), datas[1].squeeze(2), datas[2].squeeze(2),  process_features)

            prediction = torch.cat([prediction, p_test.detach()])
            ground_truth = torch.cat([ground_truth, label_test.detach()])

    ground_truth_np = ground_truth.cpu().detach().numpy()
    prediction_np = prediction.cpu().detach().numpy()

    fpr, tpr, thresholds = metrics.roc_curve(ground_truth_np, prediction_np)
    auc = metrics.auc(fpr, tpr)

    prediction_binary = torch.round(prediction).cpu().detach().numpy()

    f1 = metrics.f1_score(ground_truth_np, prediction_binary)
    recall = metrics.recall_score(ground_truth_np, prediction_binary)
    precision = metrics.precision_score(ground_truth_np, prediction_binary)
    acc = metrics.accuracy_score(ground_truth_np, prediction_binary)
    print(f'test_auc: {auc} f1: {f1} recall: {recall} precision: {precision} accuracy_score:{acc}\n')
    writer.add_scalar('Test_AUC', auc, epoch)
    writer.add_scalar('Test_Accuracy', acc, epoch)
    writer.add_scalar('Test_F1', f1, epoch)
    writer.add_scalar('Test_Precision', precision, epoch)
    logger.info('test_auc: ' + str(auc) + ' test_acc: ' + str(acc) + ' test_f1: ' + str(f1) + ' test_precision: ' + str(precision) + ' recall: ' + str(recall))
    return auc
