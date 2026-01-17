# ========== 第一步：必加的镜像配置 + 屏蔽警告 ==========
import warnings
warnings.filterwarnings('ignore')
import os
# 配置HuggingFace国内清华镜像源（核心关键代码！）
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

from transformers import BertTokenizer,BertModel
import jieba
import torch
import os


class SentenceCoder:
    def __init__(self,config):
        # 加载配置
        self.config=config

        # 'bert-base-chinese'模型离线地址
        bert_ch_dir=os.path.join(config.project_dir,config.base.bert_zh_dir)

        # 'bert-base-uncased'模型离线地址
        bert_en_dir=os.path.join(config.project_dir,config.base.bert_en_dir)

        # 确定数值类型
        if self.config.model.device=="gpu":
            self.device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device=torch.device("cpu")
        self.dtype=torch.float32
        

        # 中文以字的颗粒度来分词
        # ids范围：0~21127
        # embedding维度：768
        # seqence最大长度: 512
        #'[CLS]'起始, '[SEP]'结束, 'maphore'占位符]
        self.tokenizer_ch=BertTokenizer.from_pretrained(bert_ch_dir)
        self.bert_model_ch=BertModel.from_pretrained(bert_ch_dir,
                                                     torch_dtype=self.dtype,
                                                     device_map=self.device).eval()
        

        # 英文以字的颗粒度来分词
        # ids范围：0~30522
        # embedding维度：768
        # seqence最大长度: 512
        #'[CLS]'起始, '[SEP]'结束, 'maphore'占位符]
        self.tokenizer_en = BertTokenizer.from_pretrained(bert_en_dir)
        self.bert_model_en=BertModel.from_pretrained(bert_en_dir,
                                                     torch_dtype=self.dtype,
                                                     device_map=self.device).eval()
    def encode_en(self,sentences):
        
        input_info = self.tokenizer_en(
            sentences,
            truncation=True,       # 超长句子截断
            padding="max_length",  # 不足max_length则填充
            max_length=self.config.base.max_en_len,         # 设定最大序列长度
            return_tensors="pt"    # 返回PyTorch张量（也可以是"tf"）
        )
        input_info={k:v.to(self.device) for k,v in input_info.items()}
        with torch.no_grad():
            output=self.bert_model_en(**input_info)
        word_embeddings=output.last_hidden_state#[batch_size,seq_len,embedding_dim]
        sent_embeddings=output.pooler_output#[batch_size,embedding_dim]

        str_ids=input_info["input_ids"]
        str_vecs=word_embeddings.to(torch.float)
        str_mask=input_info["attention_mask"].to(torch.float)
        return str_ids,str_vecs,str_mask

    def encode_zh(self,sentences):
        input_info=self.tokenizer_ch(
            sentences,
            padding='max_length',
            truncation=True,
            max_length=self.config.base.max_zh_len,
            return_tensors='pt'
        )
        input_info={k:v.to(self.device) for k,v in input_info.items()}
        with torch.no_grad():
            output=self.bert_model_ch(**input_info)
        word_embeddings=output.last_hidden_state#[batch_size,seq_len,embedding_dim]
        sent_embeddings=output.pooler_output#[batch_size,embedding_dim]




        str_ids=input_info["input_ids"]
        str_mask=input_info["attention_mask"]
        
        # ids 输入的处理
        ids_decoderin=str_ids.clone()
        ids_decoderin[ids_decoderin==102]=0

        # ids 输出的处理
        str_ids_cl=str_ids.clone()
        ids_decoderout=str_ids*0
        
        for index,ids in enumerate(str_ids_cl) :
            ids_t=ids[1:]
            ids_t=torch.cat([ids_t,torch.tensor([0],device=self.device)],dim=0)
            ids_decoderout[index,:]=ids_t
   
        # token type 和 掩码的处理
        token_type_ids=ids_decoderin.clone()
        token_type_ids=0*token_type_ids
        decoderin_mask=ids_decoderin.clone()
        decoderin_mask[decoderin_mask!=0]=1
        # 处理
        ids_decoderin=ids_decoderin.to(torch.int64).to(self.device)
        ids_decoderout=ids_decoderout.to(torch.int64).to(self.device)
        token_type_ids=token_type_ids.to(torch.int64).to(self.device)
        decoderin_mask=decoderin_mask.to(torch.int64).to(self.device)
        str_vecs=word_embeddings.to(torch.float).to(self.device)
    
        
        # 向量的处理
        return ids_decoderin,str_vecs,decoderin_mask,ids_decoderout
    
    def ids_2_words_zh(self,ids):
 
        ids=ids.squeeze()
        strs=[]
        if ids.dim()==2:
            for i in range(ids.shape[0]):
                single_sentence_ids=ids[i]
                single_sentence_ids=[id for id in single_sentence_ids if id!=0]
                words=self.tokenizer_ch.convert_ids_to_tokens(single_sentence_ids)
                sentence="".join(words)
                strs.append(sentence)
        else:
            words=self.tokenizer_ch.convert_ids_to_tokens(ids)
            sentence="".join(words)
            strs.append(sentence)
        return strs
    
    def ids_2_words_en(self,ids):
 
        ids=ids.squeeze()
        strs=[]
        if ids.dim()==2:
            for i in range(ids.shape[0]):
                single_sentence_ids=ids[i]
                single_sentence_ids=[id for id in single_sentence_ids if id!=0]
                words=self.tokenizer_en.convert_ids_to_tokens(single_sentence_ids)
                sentence=" ".join(words)
                strs.append(sentence)
        else:
            words=self.tokenizer_en.convert_ids_to_tokens(ids)
            sentence=" ".join(words)
            strs.append(sentence)
        return strs