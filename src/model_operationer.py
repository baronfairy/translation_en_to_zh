import torch
import torch.nn as nn


class ModelOperationer:
    def __init__(self,config,dataset_loaders,model,sentence_encoder):
        self.config = config
        self.train_dataset_loader,self.val_dataset_loader,self.test_dataset_loader = dataset_loaders
        self.model = model
        self.sentence_encoder = sentence_encoder
        self.criterion=nn.NLLLoss(ignore_index=0)
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=self.config.train.learning_rate)
        if self.config.model.device=="gpu":
            self.device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device=torch.device("cpu")
    
    def epoch_train(self,epoch_index):
        print(f"current grad is {torch.is_grad_enabled()}")
        self.model.train()
        self.optimizer.grad_enabled=True
        self.optimizer.zero_grad()

        for index,batch in enumerate(self.train_dataset_loader):
            en_seqens,zh_seqens=batch
            en_ids,en_vecs,en_mask=self.sentence_encoder.encode_en(en_seqens).to(self.device)
            zh_ids,zh_vecs,zh_mask=self.sentence_encoder.encode_zh(zh_seqens).to(self.device)
            x=(en_ids,en_vecs,en_mask,zh_ids,zh_vecs,zh_mask)
            y=self.model(x)
            loss=self.criterion(y.reshape(-1,y.shape[-1]),zh_ids.reshape(-1))
            loss.backward()
            self.optimizer.step()


            pred_word_idx = torch.argmax(y, dim=-1) 
            pred_words=sentence_coder.ids_2_words_zh(pred_word_idx)

            print(f"第{epoch_index}|{self.config.train.num_epochs}轮，\
                    第{index}|{len(self.train_dataset_loader)}个batch的loss是{loss.item()}")
    def train(self):
        for epoch_index in enumerate(range(self.config.train.num_epochs)):
            self.epoch_train(epoch_index)
            self.evaluate()

    def evaluate():
        # for index,batch in enumerate()

    def predict():
        pass