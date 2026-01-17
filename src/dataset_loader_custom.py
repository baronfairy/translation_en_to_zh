from torch.utils.data import dataloader,Dataset
import torch

class DatasetCustom(Dataset):
    def __init__(self,data_set,config,split="train"):
        super().__init__()
        self.config=config
        self.x,self.y=data_set[split]

    def __len__(self):
        return len(self.x)
    
    def __getitem__(self, index):
        en_str=self.x[index]
        ch_str=self.y[index]
        return en_str,ch_str
        
def get_loader(data,config,split="train"):
    dataset=DatasetCustom(data,config,split)
    loader=dataloader.DataLoader(dataset,
                                 batch_size=config.train.batch_size,
                                 num_workers=config.train.numberprocessors,
                                 shuffle=config.train.shuffle)
    return loader