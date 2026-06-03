import torch
from torch import nn
from .process_features import (ProcessFeatureEncoder, TCNProcessFeatureEncoder, GatedFusion, 
                              QuestionRNNEncoder, ReadFeatureFusion)


class DKVMNHeadGroup(nn.Module):
    def __init__(self, memory_size, memory_state_dim, is_write):
        super(DKVMNHeadGroup, self).__init__()
        """"
        Parameters
            memory_size:        scalar
            memory_state_dim:   scalar
            is_write:           boolean
        """
        self.memory_size = memory_size
        self.memory_state_dim = memory_state_dim
        self.is_write = is_write
        if self.is_write:
            self.erase = torch.nn.Linear(self.memory_state_dim, self.memory_state_dim, bias=True)
            self.add = torch.nn.Linear(self.memory_state_dim, self.memory_state_dim, bias=True)
            
            nn.init.kaiming_normal_(self.erase.weight)
            nn.init.kaiming_normal_(self.add.weight)
            nn.init.constant_(self.erase.bias, 0)
            nn.init.constant_(self.add.bias, 0)

    def addressing(self, q, memory_key):
        """
        Parameters
            input:                  Shape (batch_size, control_state_dim)
            memory:                 Shape (memory_size, memory_state_dim)
        Returns
            correlation_weight:     Shape (batch_size, memory_size)
        """
        
        similarity_score = torch.matmul(q, torch.t(memory_key))
        correlation_weight = torch.nn.functional.softmax(similarity_score, dim=1)  # Shape: (batch_size, memory_size)
        return correlation_weight

    def reader(self, correlation, memory_value):
        """
        Parameters
            control_input:  Shape (batch_size, control_state_dim)
            memory:         Shape (batch_size, memory_size, memory_state_dim)
            read_weight:    Shape (batch_size, memory_size)
        Returns
            read_content:   Shape (batch_size,  memory_state_dim)
        """
        correlation = correlation.view(-1, 1)
        memory = memory_value.view(-1, self.memory_state_dim)

        rc = torch.mul(correlation, memory)
        read_content = rc.view(-1, self.memory_size, self.memory_state_dim)
        read_content = torch.sum(read_content, dim=1)

        return read_content

    def writer(self, qa, memory_value, correlation):
        """
        Parameters
            qa:             Shape (batch_size, control_state_dim)
            memory:         Shape (batch_size, memory_size, memory_state_dim)
            correlation:    Shape (batch_size, memory_size)
        Returns
            new_memory:     Shape (batch_size, memory_size, memory_state_dim)
        """
        assert self.is_write
        erase_signal = torch.sigmoid(self.erase(qa))
        add_signal = torch.tanh(self.add(qa))

        erase_reshape = erase_signal.view(-1, 1, self.memory_state_dim)
        add_reshape = add_signal.view(-1, 1, self.memory_state_dim)
        write_weight_reshape = correlation.view(-1, self.memory_size, 1)
        erase_mult = torch.mul(erase_reshape, write_weight_reshape)
        add_mul = torch.mul(add_reshape, write_weight_reshape)
        new_memory = memory_value * (1 - erase_mult) + add_mul
        return new_memory


class Memory(nn.Module):
    def __init__(self, memory_size, memory_key_state_dim, memory_value_state_dim, init_memory_key, qa_embed_dim, q_embed_dim):
        super(Memory, self).__init__()
        self.memory_size = memory_size
        self.memory_key_state_dim = memory_key_state_dim
        self.memory_value_state_dim = memory_value_state_dim

        self.key_head = DKVMNHeadGroup(memory_size=self.memory_size,
                                       memory_state_dim=self.memory_key_state_dim,
                                       is_write=False)

        self.value_head = DKVMNHeadGroup(memory_size=self.memory_size,
                                         memory_state_dim=self.memory_value_state_dim,
                                         is_write=True)
        self.memory_key = init_memory_key
        self.memory_value = None

        # 过程特征编码器（write阶段）
        self.process_encoder = ProcessFeatureEncoder(hidden_dim=32)
        # TCN过程特征编码器
        self.tcn_process_encoder = TCNProcessFeatureEncoder(input_dim=4, hidden_dim=32)
        # 门控融合模块
        self.fusion = GatedFusion(qa_embed_dim=qa_embed_dim, hidden_dim=32)
        
        # 问题RNN编码器（read阶段）
        self.question_rnn_encoder = QuestionRNNEncoder(q_embed_dim=q_embed_dim, hidden_dim=32)
        # 读取特征融合模块
        self.read_fusion = ReadFeatureFusion(q_embed_dim=q_embed_dim, hidden_dim=32)

    def init_value_memory(self, memory_value):
        self.memory_value = memory_value

    def attention(self, q):
        correlation_weight = self.key_head.addressing(q, self.memory_key)
        return correlation_weight

    def read(self, correlation):
        read_content = self.value_head.reader(correlation, self.memory_value)
        return read_content


    def write(self, qa, correlation, process_features=None):
        """
        Write阶段，现在TCN处理在模型层面完成
        qa: (batch, qa_embed_dim) 或 (batch, fused_dim)
        """
        memory_value = self.value_head.writer(qa, self.memory_value, correlation)

        self.memory_value = memory_value
        return self.memory_value

        # self.memory_value = nn.Parameter(memory_value.data)
        # return self.memory_value
