import os
import pandas as pd
import numpy as np
import re   

class DataPreprocessor:
    def __init__(self, config):
        self.config = config

    def process_data(self):
        # read english sentence data
        en_sentences=[]
        train_en_path=os.path.join(self.config.project_dir,self.config.data.input_file)
        try:
            with open(train_en_path,'r',encoding="utf-8") as f:
                for line in f:
                    en_sentences.append(line.strip())
        except FileNotFoundError as e:
            print(f"{train_en_path} the train en file not founded:{e}")
            raise
        except Exception as e:
            print(f"Error during reading train en file{train_en_path}:{e}")
            raise
        else:
            print(f"{train_en_path}:file read successfully, total lines:{len(en_sentences)}")

        
        # read chinese sentence data
        zh_sentences=[]
        train_zh_path=os.path.join(self.config.project_dir,self.config.data.target_file)
        try:
            with open(train_zh_path,'r',encoding="utf-8") as f:
                for line in f:
                    zh_sentences.append(line.strip())
        except FileNotFoundError as e:
            print(f"{train_zh_path} the train zh file not founded:{e}")
            raise
        except Exception as e:
            print(f"Error during reading train zh file{train_zh_path}:{e}")
            raise
        else:
            print(f"{train_zh_path}:file read successfully, total lines:{len(zh_sentences)}")

        
        # read english validate sentence data
        val_en_sentences=[]
        val_en_path=os.path.join(self.config.project_dir,self.config.data.val_input_file)
        sgm_pattern=re.compile(r'<seg id="\d+">(.*?)</seg>',re.S)
        try:
            with open(val_en_path,'r',encoding="utf-8") as f:
                sgm_content=f.read()
                val_en_sentences=[sentence.strip() for sentence in sgm_pattern.findall(sgm_content) if sentence.strip()!='']
        except FileNotFoundError as e:
            print(f"{val_en_path} the val en file not founded:{e}")
            raise
        except Exception as e:
            print(f"Error during reading val en file{val_en_path}:{e}")
            raise
        else:
            print(f"{val_en_path}:file read successfully, total lines:{len(val_en_sentences)}")

        # read chinese validate sentence data
        val_zh_sentences=[]
        val_zh_path=os.path.join(self.config.project_dir,self.config.data.val_target_file)
        sgm_pattern=re.compile(r'<seg id="\d+">(.*?)</seg>',re.S)
        try:
            with open(val_zh_path,'r',encoding="utf-8") as f:
                sgm_content=f.read()
                val_zh_sentences=[sentence.strip() for sentence in sgm_pattern.findall(sgm_content) if sentence.strip()!='']
        except FileNotFoundError as e:
            print(f"{val_zh_path} the val zh file not founded:{e}")
            raise
        except Exception as e:
            print(f"Error during reading val zh file{val_zh_path}:{e}")
            raise
        else:
            print(f"{val_zh_path}:file read successfully, total lines:{len(val_zh_sentences)}")

        # 分割数据集
        train_en_sentences=en_sentences
        train_zh_sentences=zh_sentences
        len_val=len(val_en_sentences)*8//10
        test_en_sentences=val_en_sentences[len_val:]
        test_zh_sentences=val_zh_sentences[len_val:]
        val_en_sentences=val_en_sentences[:len_val]
        val_zh_sentences=val_zh_sentences[:len_val]

        return {
            "train": (train_en_sentences,train_zh_sentences),
            "val": (val_en_sentences,val_zh_sentences),
            "test": (test_en_sentences,test_zh_sentences)
        }
