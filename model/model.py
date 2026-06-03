import torch
import torch.nn as nn
from model.memory import Memory
import torch.nn.functional as F
from torch.distributions import Categorical


class PGKT(nn.Module):
    def __init__(self, questions, batch_size, q_embed_dim, qa_embed_dim, q_level, s_level, memory_size,
                 memory_key_state_dim, memory_value_state_dim, device,
                 process_feature_weight=1.0, gumbel_tau=1.0):  # 1. 构造函数增加参数
        super(PGKT, self).__init__()
        self.questions = questions
        self.q_embed_dim = q_embed_dim
        self.qa_embed_dim = qa_embed_dim
        self.q_level = q_level
        self.q_level_dim = 32
        self.s_level = s_level
        self.s_level_dim = 32
        self.device = device
        self.memory_size = memory_size
        self.memory_key_state_dim = memory_key_state_dim
        self.memory_value_state_dim = memory_value_state_dim

        # 2. 保存为类属性
        self.process_feature_weight = process_feature_weight
        self.gumbel_tau = gumbel_tau

        self.sigmoid = torch.nn.Sigmoid()
        self.q_embed = nn.Embedding(self.questions + 1, self.q_embed_dim, padding_idx=0)
        self.qa_embed = nn.Embedding(2 * self.questions + 1, self.qa_embed_dim, padding_idx=0)

        self.init_memory_key = nn.Parameter(torch.randn(self.memory_size, self.memory_key_state_dim))
        nn.init.kaiming_normal_(self.init_memory_key)

        self.init_memory_value = nn.Parameter(torch.randn(self.memory_size, self.memory_value_state_dim))
        nn.init.kaiming_normal_(self.init_memory_value)

        self.Memory = Memory(memory_size=self.memory_size,
                             memory_key_state_dim=self.memory_key_state_dim,
                             memory_value_state_dim=self.memory_value_state_dim,
                             init_memory_key=self.init_memory_key,
                             qa_embed_dim=self.qa_embed_dim,
                             q_embed_dim=self.q_embed_dim)

        self.lin_que = nn.Linear(q_embed_dim + self.memory_size, q_embed_dim + self.memory_size)
        self.lin_stu = nn.Linear(qa_embed_dim + self.memory_size, qa_embed_dim + self.memory_size)
        self.out_que = nn.Linear(q_embed_dim + self.memory_size, self.q_level)
        self.out_stu = nn.Linear(qa_embed_dim + self.memory_size, self.s_level)

        self.que_matrix = nn.Parameter(torch.randn(self.q_level, self.q_level_dim).to(self.device), requires_grad=True)
        self.stu_matrix = nn.Parameter(torch.randn(self.s_level, self.s_level_dim).to(self.device), requires_grad=True)

        total_pred_dim = (
                self.q_level_dim
                + self.qa_embed_dim
                + self.q_embed_dim
                + 32
        )

        self.pred_mlp = nn.Sequential(
            nn.LayerNorm(total_pred_dim),
            nn.Linear(total_pred_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
        self.rnn_pred_adapter = nn.Linear(32, 32)

        nn.init.kaiming_normal_(
            self.rnn_pred_adapter.weight,
            mode='fan_out',
            nonlinearity='relu'
        )
        nn.init.constant_(self.rnn_pred_adapter.bias, 0)

    def init_params(self):
        for module in self.pred_mlp:
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(
                    module.weight,
                    mode='fan_out',
                    nonlinearity='relu'
                )
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

    def init_embeddings(self):
        nn.init.kaiming_normal_(self.q_embed.weight)
        nn.init.kaiming_normal_(self.qa_embed.weight)

    def forward(self, q_data, qa_data, ground_truth, process_features=None, training_stage=None):
        """
        前向传播，支持两阶段特征
        """
        if training_stage is None:
            training_stage = self.process_feature_weight

        stu_len = q_data.shape[0]
        seq_len = q_data.shape[1]

        q_embed_data = self.q_embed(q_data)
        qa_embed_data = self.qa_embed(qa_data)

        slice_q_embed_data = torch.chunk(q_embed_data, seq_len, 1)
        slice_qa_embed_data = torch.chunk(qa_embed_data, seq_len, 1)

        tcn_outputs = None
        if process_features is not None:
            attempt, ms_response, hint, first_action = process_features

            attempt = torch.log1p(attempt.float())
            ms_response = torch.log1p(ms_response.float())
            hint = torch.log1p(hint.float())

            attempt = (attempt - attempt.mean()) / (attempt.std(unbiased=False) + 1e-8)
            ms_response = (ms_response - ms_response.mean()) / (ms_response.std(unbiased=False) + 1e-8)
            hint = (hint - hint.mean()) / (hint.std(unbiased=False) + 1e-8)
            first_action = first_action.float()

            process_sequence = torch.stack([attempt, ms_response, hint, first_action], dim=-1)
            process_sequence = torch.nan_to_num(process_sequence, nan=0.0, posinf=0.0, neginf=0.0)
            tcn_outputs = self.Memory.tcn_process_encoder(process_sequence)

        rnn_outputs = None
        if q_embed_data is not None:
            rnn_outputs = self.Memory.question_rnn_encoder(q_embed_data)

        memory_value = self.init_memory_value.unsqueeze(0).expand(stu_len, -1, -1).clone()
        self.Memory.init_value_memory(memory_value)

        output_list = []
        prob_list = []

        for i in range(seq_len):
            q = slice_q_embed_data[i].squeeze(1)

            if rnn_outputs is not None and training_stage > 0:
                curr_rnn_output = rnn_outputs[:, i, :]
                enhanced_q = self.Memory.read_fusion(q, curr_rnn_output, training_stage)
            else:
                enhanced_q = q

            correlation = self.Memory.attention(enhanced_q)
            ques_h = torch.cat([q, correlation], dim=1)

            logits_que = self.out_que(F.relu(self.lin_que(ques_h)))

            sample_mq_onehot = F.gumbel_softmax(logits_que, tau=self.gumbel_tau, hard=True)
            emb_mq = torch.matmul(sample_mq_onehot, self.que_matrix)

            read_content = self.Memory.read(correlation)
            stu_h = torch.cat([read_content, correlation], dim=1)

            logits_stu = self.out_stu(F.relu(self.lin_stu(stu_h)))
            # 5. 使用动态传入的 gumbel_tau 替代硬编码的 1.0
            sample_ms_onehot = F.gumbel_softmax(logits_stu, tau=self.gumbel_tau, hard=True)
            emb_ms = torch.matmul(sample_ms_onehot, self.stu_matrix)

            qa = slice_qa_embed_data[i].squeeze(1)
            if tcn_outputs is not None and training_stage > 0:
                curr_tcn_output = tcn_outputs[:, i, :]
                fused_qa = self.Memory.fusion(qa, curr_tcn_output, training_stage)
                self.Memory.write(fused_qa, correlation)
            else:
                self.Memory.write(qa, correlation)

            gap = emb_mq - emb_ms

            if rnn_outputs is not None and training_stage > 0:
                curr_rnn_output = rnn_outputs[:, i, :]
                adapted_rnn = self.rnn_pred_adapter(curr_rnn_output)
                predict_x = torch.cat([read_content, gap, q, adapted_rnn], dim=1)
            else:
                predict_x = torch.cat([gap, read_content, q], dim=1)

            output = self.pred_mlp(predict_x)
            prob = self.sigmoid(output)

            output_list.append(output.squeeze(1))
            prob_list.append(prob.squeeze(1))

        output_tensor = torch.stack(output_list, dim=1).to(self.device)
        prob_tensor = torch.stack(prob_list, dim=1).to(self.device)

        mask = ground_truth.view(-1).ge(1)
        pred = torch.masked_select(prob_tensor.view(-1), mask)
        out = torch.masked_select(output_tensor.view(-1), mask)
        target = torch.masked_select(ground_truth.view(-1), mask) - 1

        BCELoss = torch.nn.BCEWithLogitsLoss()
        bce = BCELoss(out.view(-1).float(), target.float())
        loss_all = bce
        return loss_all, pred, target