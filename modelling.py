import os
import pickle
import pandas as pd
import torch
from torch.utils.data import Dataset,DataLoader
from transformers import GPTNeoTokenizer
from sklearn.model_selection import train_test_split
from model import CADLFSA
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR

TRAIN_PATH="Data/preprocessed/train.csv"
TEST_PATH="Data/preprocessed/test.csv"
MODEL_DIR="model"

MODEL_NAME="EleutherAI/gpt-neo-125M"
MAX_LEN=128
BATCH_SIZE=32
LR=3e-4
EPOCHS=100
WEIGHT_DECAY=1e-4
PATIENCE=10
GAMMA=0.5

DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(MODEL_DIR,exist_ok=True)

tokenizer=GPTNeoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.pad_token=tokenizer.eos_token

class SentimentDataset(Dataset):
    def __init__(self,df):
        self.texts=df.iloc[:,0].astype(str).tolist()
        self.labels=df.iloc[:,1].tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self,idx):
        enc=tokenizer(self.texts[idx],max_length=MAX_LEN,padding="max_length",truncation=True,return_tensors="pt")
        return{
            "input_ids":enc["input_ids"].squeeze(0),
            "attention_mask":enc["attention_mask"].squeeze(0),
            "label":torch.tensor(self.labels[idx],dtype=torch.long)
        }

def load_data():
    train_df=pd.read_csv(TRAIN_PATH)
    test_df=pd.read_csv(TEST_PATH)
    train_loader=DataLoader(SentimentDataset(train_df),batch_size=BATCH_SIZE,shuffle=True)
    test_loader=DataLoader(SentimentDataset(test_df),batch_size=BATCH_SIZE,shuffle=False)
    return train_loader,test_loader

def build_model():
    model=CADLFSA().to(DEVICE)
    criterion=nn.CrossEntropyLoss()
    optimizer=AdamW(model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)
    scheduler=StepLR(optimizer,step_size=PATIENCE,gamma=GAMMA)
    return model,criterion,optimizer,scheduler

def create_history():
    return{
        "train_loss":[],
        "train_acc":[],
        "val_loss":[],
        "val_acc":[]
    }

train_loader,test_loader=load_data()
model,criterion,optimizer,scheduler=build_model()
history=create_history()

best_acc=0.0
early_stop=0

def train_epoch():
    model.train()
    loss_sum=0
    correct=0
    total=0

    for batch in train_loader:
        input_ids=batch["input_ids"].to(DEVICE)
        attention_mask=batch["attention_mask"].to(DEVICE)
        labels=batch["label"].to(DEVICE)

        optimizer.zero_grad()

        outputs=model(input_ids,attention_mask)
        loss=criterion(outputs,labels)

        loss.backward()
        optimizer.step()

        loss_sum+=loss.item()*labels.size(0)
        preds=outputs.argmax(1)
        correct+=(preds==labels).sum().item()
        total+=labels.size(0)

    return loss_sum/total,100*correct/total

@torch.no_grad()
def validate():
    model.eval()
    loss_sum=0
    correct=0
    total=0

    for batch in test_loader:
        input_ids=batch["input_ids"].to(DEVICE)
        attention_mask=batch["attention_mask"].to(DEVICE)
        labels=batch["label"].to(DEVICE)

        outputs=model(input_ids,attention_mask)
        loss=criterion(outputs,labels)

        loss_sum+=loss.item()*labels.size(0)
        preds=outputs.argmax(1)
        correct+=(preds==labels).sum().item()
        total+=labels.size(0)

    return loss_sum/total,100*correct/total

for epoch in range(EPOCHS):
    train_loss,train_acc=train_epoch()
    val_loss,val_acc=validate()

    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    scheduler.step()

    print(f"Epoch {epoch+1}/{EPOCHS} Train Loss:{train_loss:.4f} Train Acc:{train_acc:.2f}% Val Loss:{val_loss:.4f} Val Acc:{val_acc:.2f}%")

    if val_acc>best_acc:
        best_acc=val_acc
        early_stop=0
        torch.save(model.state_dict(),os.path.join(MODEL_DIR,"best_model.pth"))
        with open(os.path.join(MODEL_DIR,"history.pkl"),"wb") as f:
            pickle.dump(history,f)
    else:
        early_stop+=1
        if early_stop>=PATIENCE:
            print("Early stopping")
            break

print(f"Best Validation Accuracy : {best_acc:.2f}%")
print("Training Completed")

