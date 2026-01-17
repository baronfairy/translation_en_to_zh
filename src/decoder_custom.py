import torch.nn as nn
import torch.nn.functional as F
import torch

class CustomTransformerDecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        # 获取配置信息
        self.config = config
        self.hidden_dim=self.config.base.embedding_dim
        self.num_heads=self.config.model.num_heads
        self.dropout_value=self.config.model.dropout
        self.forward_size=self.config.model.forward_size

        # 自定义层
        self.self_attn = nn.MultiheadAttention(self.hidden_dim,
                                                    self.num_heads,
                                                    dropout=self.dropout_value,
                                                    batch_first=True)
        self.multihead_attn = nn.MultiheadAttention(self.hidden_dim,
                                                    self.num_heads,
                                                    dropout=self.dropout_value,
                                                    batch_first=True)
        self.linear1 = nn.Linear(self.hidden_dim, self.forward_size)
        self.linear2 = nn.Linear(self.forward_size, self.hidden_dim)
        self.norm1=nn.LayerNorm(self.hidden_dim)
        self.norm2=nn.LayerNorm(self.hidden_dim)
        self.norm3=nn.LayerNorm(self.hidden_dim)
        self.dropout1=nn.Dropout(self.dropout_value)
        self.dropout2=nn.Dropout(self.dropout_value)
        self.dropout3=nn.Dropout(self.dropout_value)


    def forward(self,tgt,memory, **kwargs):
        
        # 从kwargs中解包所有掩码参数，没有传入则为None，完美适配所有场景
        target_encode=tgt
        source_encode=memory
        tgt_mask = kwargs.get('tgt_mask', None)
        memory_mask = kwargs.get('memory_mask', None)
        tgt_key_padding_mask = kwargs.get('tgt_key_padding_mask', None)
        memory_key_padding_mask = kwargs.get('memory_key_padding_mask', None)

        # 自注意力层
        target_attent=self.self_attn(target_encode,
                                    target_encode,
                                    target_encode,
                                    attn_mask=tgt_mask,
                                    key_padding_mask=tgt_key_padding_mask)[0]

        target_part=target_encode+self.dropout1(target_attent)
        target_part=self.norm1(target_part)

        # 交互注意力层
        source_target_cross_attent=self.multihead_attn(target_part,
                                                        source_encode,
                                                        source_encode,
                                                        attn_mask=memory_mask,
                                                        key_padding_mask=memory_key_padding_mask)[0]
        cross_part=target_part+self.dropout2(source_target_cross_attent)
        cross_part=self.norm2(cross_part)

        # 前馈层
        forward_part=self.linear1(cross_part)
        forward_part=self.dropout3(forward_part)
        forward_part=self.linear2(forward_part)
        forward_part=self.norm3(cross_part+forward_part)

        return forward_part

        

class CustomDecoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        # 加载配置
        self.config=config
        self.output_vocab_size=self.config.model.output_vocab_size
        self.encoding_dim=self.config.base.embedding_dim
        self.num_decoder_layers=self.config.model.num_layers


        self.single_decoder_layers=CustomTransformerDecoderLayer(self.config)
        self.decoder=nn.TransformerDecoder(decoder_layer=self.single_decoder_layers,
                                           num_layers=self.num_decoder_layers)
        self.fcn=nn.Linear(self.encoding_dim, self.output_vocab_size)
        self.soft_activation=nn.LogSoftmax(dim=-1)

    def forward(self,x):

        en_ids,en_vecs,en_mask,ch_ids,ch_vecs,ch_mask=x
        target_mask=self.create_causal_mask(ch_vecs)
        
        cro_mask=en_mask                 #self.create_cross_mask(en_ids)
        target_padding_mask=ch_mask      #self.create_target_padding_mask(ch_ids)
        
        # decoder部分
        decoder_output=self.decoder(ch_vecs,                # 目标序列嵌入 [batch, tgt_len, hidden_dim]
                                    en_vecs,             # 编码器输出 [batch, src_len, hidden_dim]
                                    tgt_mask=target_mask,       # 因果掩码 由你create_causal_mask生成
                                    tgt_key_padding_mask=target_padding_mask, # 目标序列PAD掩码
                                    memory_key_padding_mask=cro_mask, # 源序列PAD掩码
                                    )
        # 
        # 全连接层
        model_output=self.fcn(decoder_output)
        model_output=self.soft_activation(model_output)
        return model_output
    
    # 创建目标序列的因果掩码，仿真编码器看到目标序列的超前信息
    def create_causal_mask(self, target_seq):
        device = target_seq.device
        seqence_length = target_seq.size(1)
        # 改动点：1.dtype改为torch.float  2.把True/False 变成 0.0/-inf  核心一行搞定
        mask = torch.triu(torch.full((seqence_length, seqence_length), float('-inf'), dtype=torch.float, device=device), diagonal=1)
        return mask
    
    # 创建源序列的填充掩码，屏蔽无效填充对应的计算
    def create_cross_mask(self,source_ids):
        # 交互注意力掩码（forward里写）
        # source_ids=source_ids.squeeze()
        cross_mask = (source_ids== 0)
        return cross_mask
    
    # 创建目标序列的填充掩码，屏蔽无效填充对应的计算
    def create_target_padding_mask(self,target_ids):
        # target_ids=target_ids.squeeze()
        padding_mask=(target_ids==0)
        return padding_mask
