import torch
import torch.nn as nn
import torch.nn.functional as F
class ProcessFeatureEncoder(nn.Module):
    """
    过程特征编码器，用于编码write阶段的行为特征
    """
    def __init__(self, hidden_dim=32):
        super(ProcessFeatureEncoder, self).__init__()
        self.hidden_dim = hidden_dim
        
        # 编码各个行为特征
        self.attempt_encoder = nn.Linear(1, hidden_dim // 4)
        self.response_time_encoder = nn.Linear(1, hidden_dim // 4)
        self.hint_encoder = nn.Linear(1, hidden_dim // 4)
        self.first_action_encoder = nn.Linear(1, hidden_dim // 4)
        
        # 特征融合层
        self.fusion_layer = nn.Linear(hidden_dim, hidden_dim)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for module in [self.attempt_encoder, self.response_time_encoder, 
                      self.hint_encoder, self.first_action_encoder, 
                      self.fusion_layer]:
            nn.init.kaiming_normal_(module.weight)
            nn.init.constant_(module.bias, 0)
    
    def forward(self, attempt_count, response_time, hint_count, first_action):
        """
        编码过程特征
        
        Args:
            attempt_count: 尝试次数 (batch_size, 1)
            response_time: 响应时间 (batch_size, 1)
            hint_count: 提示次数 (batch_size, 1)
            first_action: 首次操作 (batch_size, 1)
        
        Returns:
            encoded_features: 编码后的特征 (batch_size, hidden_dim)
        """
        # 确保输入是浮点型
        attempt_count = attempt_count.float().unsqueeze(-1)
        response_time = response_time.float().unsqueeze(-1)
        hint_count = hint_count.float().unsqueeze(-1)
        first_action = first_action.float().unsqueeze(-1)
        
        # 编码各个特征
        attempt_emb = F.relu(self.attempt_encoder(attempt_count))
        response_emb = F.relu(self.response_time_encoder(response_time))
        hint_emb = F.relu(self.hint_encoder(hint_count))
        action_emb = F.relu(self.first_action_encoder(first_action))
        
        # 拼接所有特征
        combined_features = torch.cat([attempt_emb, response_emb, hint_emb, action_emb], dim=-1)
        
        # 融合特征
        encoded_features = F.relu(self.fusion_layer(combined_features))
        
        return encoded_features


class TCNProcessFeatureEncoder(nn.Module):
    """
    使用TCN（时序卷积网络）处理过程特征，适用于序列输入。
    输入: (batch, seq_len, feature_dim)
    输出: (batch, seq_len, hidden_dim) - 保持每个时间步的输出
    使用因果卷积确保不泄露未来信息
    """
    def __init__(self, input_dim=4, hidden_dim=32, kernel_size=3, num_layers=2, dropout=0.2):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.num_layers = num_layers
        
        layers = []
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            # 使用因果卷积，padding=(kernel_size-1)确保因果性
            conv = nn.Conv1d(in_dim, hidden_dim, kernel_size, 
                           padding=(kernel_size-1), bias=True)
            layers.append(conv)
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_dim))  # 添加批归一化
            layers.append(nn.Dropout(dropout))  # 添加dropout
            
        self.tcn = nn.Sequential(*layers)
        self._init_weights()
        
    def _init_weights(self):
        """初始化权重"""
        for module in self.tcn.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
        
    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        x = x.float()
        x = x.transpose(1, 2)  # (batch, input_dim, seq_len)
        out = self.tcn(x)      # (batch, hidden_dim, seq_len + padding)
        
        # 移除因果卷积产生的额外padding，保持原始序列长度
        if self.kernel_size > 1:
            out = out[:, :, :-(self.kernel_size-1)]
        
        out = out.transpose(1, 2)  # (batch, seq_len, hidden_dim)
        return out


class GatedFusion(nn.Module):
    """
    改进的门控融合模块：保持qa_embed的原始信息，TCN特征作为补充
    输入: (batch, qa_embed_dim), (batch, hidden_dim)
    输出: (batch, qa_embed_dim) - 保持原始维度
    """
    def __init__(self, qa_embed_dim, hidden_dim):
        super().__init__()
        self.qa_embed_dim = qa_embed_dim
        self.hidden_dim = hidden_dim
        
        # TCN特征适配器：将TCN特征适配到qa_embed维度
        self.tcn_adapter = nn.Linear(hidden_dim, qa_embed_dim)
        
        # 门控网络：决定TCN特征的权重
        self.gate = nn.Sequential(
            nn.Linear(qa_embed_dim + hidden_dim, qa_embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),  # 增加dropout
            nn.Linear(qa_embed_dim // 2, qa_embed_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.3),  # 增加dropout
            nn.Linear(qa_embed_dim // 4, 1),
            nn.Sigmoid()
        )
        
        # 残差连接权重
        self.residual_weight = nn.Parameter(torch.tensor(0.8))  # 初始权重偏向qa_embed
        
        self._init_weights()
        
    def _init_weights(self):
        """初始化权重"""
        nn.init.kaiming_normal_(self.tcn_adapter.weight, mode='fan_out', nonlinearity='relu')
        nn.init.constant_(self.tcn_adapter.bias, 0)
        
        for module in self.gate.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                nn.init.constant_(module.bias, 0)
                
    def forward(self, qa_embed, tcn_features, training_stage=1.0):
        """
        Args:
            qa_embed: (batch, qa_embed_dim) - 原始qa嵌入
            tcn_features: (batch, hidden_dim) - TCN过程特征
            training_stage: float - 训练阶段，0.0表示只用qa_embed，1.0表示完全融合
        Returns:
            fused_features: (batch, qa_embed_dim) - 融合后的特征
        """
        # 将TCN特征适配到qa_embed维度
        tcn_adapted = self.tcn_adapter(tcn_features)  # (batch, qa_embed_dim)
        
        # 计算门控权重
        gate_input = torch.cat([qa_embed, tcn_features], dim=-1)
        gate_weight = self.gate(gate_input)  # (batch, 1)
        
        # 根据训练阶段调整TCN特征的权重
        adjusted_gate_weight = gate_weight * training_stage
        
        # 融合：主要保持qa_embed信息，TCN特征作为补充
        # 使用残差连接确保qa_embed信息不丢失
        fused_features = qa_embed + adjusted_gate_weight * tcn_adapted
        
        return fused_features


class QuestionRNNEncoder(nn.Module):
    """
    问题序列RNN编码器，用于read阶段的问题特征增强
    输入: (batch, seq_len, q_embed_dim)
    输出: (batch, seq_len, hidden_dim) - 保持每个时间步的输出
    """
    def __init__(self, q_embed_dim, hidden_dim=32, num_layers=2, dropout=0.2):
        super().__init__()
        self.q_embed_dim = q_embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # 使用LSTM处理问题序列
        self.lstm = nn.LSTM(
            input_size=q_embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=False  # 使用单向LSTM确保因果性
        )
        
        # 输出投影层
        self.output_projection = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        
        self._init_weights()
        
    def _init_weights(self):
        """初始化权重"""
        for name, param in self.lstm.named_parameters():
            if 'weight' in name:
                nn.init.orthogonal_(param)  # LSTM权重使用正交初始化
            elif 'bias' in name:
                nn.init.constant_(param, 0)
                
        nn.init.kaiming_normal_(self.output_projection.weight, mode='fan_out', nonlinearity='relu')
        nn.init.constant_(self.output_projection.bias, 0)
        
    def forward(self, q_embeddings):
        """
        Args:
            q_embeddings: (batch, seq_len, q_embed_dim) - 问题嵌入序列
        Returns:
            question_features: (batch, seq_len, hidden_dim) - 问题时序特征
        """
        # LSTM处理序列
        lstm_out, _ = self.lstm(q_embeddings)  # (batch, seq_len, hidden_dim)
        
        # 输出投影 + dropout
        question_features = F.relu(self.output_projection(lstm_out))
        question_features = self.dropout(question_features)
        
        return question_features


class ReadFeatureFusion(nn.Module):
    """
    读取特征融合模块：融合原始q_embed和RNN增强的问题特征
    输入: (batch, q_embed_dim), (batch, hidden_dim)
    输出: (batch, q_embed_dim) - 保持原始维度
    """
    def __init__(self, q_embed_dim, hidden_dim):
        super().__init__()
        self.q_embed_dim = q_embed_dim
        self.hidden_dim = hidden_dim
        
        # RNN特征适配器：将RNN特征适配到q_embed维度
        self.rnn_adapter = nn.Linear(hidden_dim, q_embed_dim)
        
        # 门控网络：决定RNN特征的权重
        self.gate = nn.Sequential(
            nn.Linear(q_embed_dim + hidden_dim, q_embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),  # 增加dropout
            nn.Linear(q_embed_dim // 2, q_embed_dim // 4),
            nn.ReLU(),
            nn.Dropout(0.3),  # 增加dropout
            nn.Linear(q_embed_dim // 4, 1),
            nn.Sigmoid()
        )
        
        self._init_weights()
        
    def _init_weights(self):
        """初始化权重"""
        nn.init.kaiming_normal_(self.rnn_adapter.weight, mode='fan_out', nonlinearity='relu')
        nn.init.constant_(self.rnn_adapter.bias, 0)
        
        for module in self.gate.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                nn.init.constant_(module.bias, 0)
                
    def forward(self, q_embed, rnn_features, training_stage=1.0):
        """
        Args:
            q_embed: (batch, q_embed_dim) - 原始q嵌入
            rnn_features: (batch, hidden_dim) - RNN问题特征
            training_stage: float - 训练阶段，0.0表示只用q_embed，1.0表示完全融合
        Returns:
            fused_features: (batch, q_embed_dim) - 融合后的特征
        """
        # 将RNN特征适配到q_embed维度
        rnn_adapted = self.rnn_adapter(rnn_features)  # (batch, q_embed_dim)
        
        # 计算门控权重
        gate_input = torch.cat([q_embed, rnn_features], dim=-1)
        gate_weight = self.gate(gate_input)  # (batch, 1)
        
        # 根据训练阶段调整RNN特征的权重
        adjusted_gate_weight = gate_weight * training_stage
        
        # 融合：主要保持q_embed信息，RNN特征作为补充
        fused_features = q_embed + adjusted_gate_weight * rnn_adapted
        
        return fused_features