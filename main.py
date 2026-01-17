import sys
import traceback
from config.config_loader import ConfigLoader
from src.data_preprocessor import DataPreprocessor
from src.sentence_coder import SentenceCoder
from src.dataset_loader_custom import get_loader
from src.decoder_custom import CustomDecoder

import torch
import torch.nn as nn

def main():
    try:
        config=ConfigLoader().load_config()
        data_precessor=DataPreprocessor(config)
        data=data_precessor.process_data()
        sentence_coder=SentenceCoder(config)
        data_loader=get_loader(data,config,split="train")
        decoder_model=CustomDecoder(config)
        
        for index,batch in enumerate(data_loader):
            en,zh=batch
            ids_decoderin,str_vecs,decoderin_mask,ids_decoderout=sentence_coder.encode_zh(zh)

        print("训练结束！")
    except Exception as e:
        print("="*50 + " 程序运行出错 " + "="*50)
        traceback.print_exc()  # 打印完整堆栈
        error_msg = traceback.format_exc()  # 获取错误信息的字符串
        print("="*100)
        sys.exit(1)  # 报错后正常退出程序，释放资源
    finally:
        print("程序退出")

if __name__=="__main__":
    print("程序开始运行！")
    main()



