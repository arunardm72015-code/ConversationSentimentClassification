import os
import pickle
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from torch.utils.data import Dataset,DataLoader
from transformers import GPTNeoTokenizer
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,matthews_corrcoef,cohen_kappa_score,confusion_matrix,roc_curve,auc,precision_recall_curve
from sklearn.preprocessing import label_binarize

from model import CADLFSA

TRAIN_PATH="Data/preprocessed/train.csv"
TEST_PATH="Data/preprocessed/test.csv"
MODEL_PATH="model/best_model.pth"
HISTORY_PATH="model/history.pkl"
SAVE_DIR="results"

MODEL_NAME="EleutherAI/gpt-neo-125M"
MAX_LEN=128
BATCH_SIZE=32
NUM_CLASSES=7

DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(SAVE_DIR,exist_ok=True)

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

def load_loader(path,shuffle=False):
    df=pd.read_csv(path)
    return DataLoader(SentimentDataset(df),batch_size=BATCH_SIZE,shuffle=shuffle)

def load_model():
    model=CADLFSA().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH,map_location=DEVICE))
    model.eval()
    return model

def load_history():
    with open(HISTORY_PATH,"rb") as f:
        return pickle.load(f)

train_loader=load_loader(TRAIN_PATH)
test_loader=load_loader(TEST_PATH)
model=load_model()
history=load_history()

@torch.no_grad()
def predict(loader):
    y_true=[]
    y_pred=[]
    y_score=[]

    for batch in loader:
        input_ids=batch["input_ids"].to(DEVICE)
        attention_mask=batch["attention_mask"].to(DEVICE)
        labels=batch["label"].to(DEVICE)

        outputs=model(input_ids,attention_mask)
        probs=torch.softmax(outputs,dim=1)
        preds=probs.argmax(1)

        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())
        y_score.extend(probs.cpu().numpy())

    return np.array(y_true),np.array(y_pred),np.array(y_score)

train_true,train_pred,train_score=predict(train_loader)
test_true,test_pred,test_score=predict(test_loader)

def specificity(y_true,y_pred):
    cm=confusion_matrix(y_true,y_pred)
    scores=[]
    for i in range(cm.shape[0]):
        tp=cm[i,i]
        fp=cm[:,i].sum()-tp
        fn=cm[i,:].sum()-tp
        tn=cm.sum()-tp-fp-fn
        scores.append(tn/(tn+fp) if tn+fp else 0)
    return np.mean(scores)

def metrics(y_true,y_pred):
    return{
        "Accuracy":accuracy_score(y_true,y_pred),
        "Precision":precision_score(y_true,y_pred,average="weighted",zero_division=0),
        "Recall":recall_score(y_true,y_pred,average="weighted",zero_division=0),
        "F1-Score":f1_score(y_true,y_pred,average="weighted",zero_division=0),
        "MCC":matthews_corrcoef(y_true,y_pred),
        "Specificity":specificity(y_true,y_pred),
        "Cohen-Kappa":cohen_kappa_score(y_true,y_pred)
    }

train_metrics=metrics(train_true,train_pred)
test_metrics=metrics(test_true,test_pred)

metrics_df=pd.DataFrame({
    "Training":train_metrics,
    "Testing":test_metrics
})

metrics_df.to_csv(os.path.join(SAVE_DIR,"metrics.csv"))

print(metrics_df)

def plot_confusion(y_true,y_pred,name):
    cm=confusion_matrix(y_true,y_pred)
    plt.figure(figsize=(6,6))
    plt.imshow(cm,cmap="Blues")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR,f"{name}_cm.png"))
    plt.close()

def plot_roc(y_true,y_score,name):
    y_true=label_binarize(y_true,classes=np.arange(NUM_CLASSES))
    plt.figure(figsize=(6,6))
    for i in range(NUM_CLASSES):
        fpr,tpr,_=roc_curve(y_true[:,i],y_score[:,i])
        plt.plot(fpr,tpr,label=f"C{i} AUC={auc(fpr,tpr):.3f}")
    plt.plot([0,1],[0,1],"k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR,f"{name}_roc.png"))
    plt.close()

def plot_pr(y_true,y_score,name):
    y_true=label_binarize(y_true,classes=np.arange(NUM_CLASSES))
    plt.figure(figsize=(6,6))
    for i in range(NUM_CLASSES):
        p,r,_=precision_recall_curve(y_true[:,i],y_score[:,i])
        plt.plot(r,p,label=f"C{i}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR,f"{name}_pr.png"))
    plt.close()

def plot_history():
    plt.figure(figsize=(6,4))
    plt.plot(history["train_loss"],label="Train")
    plt.plot(history["val_loss"],label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR,"loss_curve.png"))
    plt.close()

    plt.figure(figsize=(6,4))
    plt.plot(history["train_acc"],label="Train")
    plt.plot(history["val_acc"],label="Validation")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(SAVE_DIR,"accuracy_curve.png"))
    plt.close()

plot_confusion(train_true,train_pred,"train")
plot_confusion(test_true,test_pred,"test")
plot_roc(train_true,train_score,"train")
plot_roc(test_true,test_score,"test")
plot_pr(train_true,train_score,"train")
plot_pr(test_true,test_score,"test")
plot_history()

def save_metrics():
    with open(os.path.join(SAVE_DIR,"metrics.txt"),"w") as f:
        f.write("Training Metrics\n")
        for k,v in train_metrics.items():
            f.write(f"{k}: {v:.4f}\n")

        f.write("\nTesting Metrics\n")
        for k,v in test_metrics.items():
            f.write(f"{k}: {v:.4f}\n")

def main():
    save_metrics()
    print("\nTraining Metrics")
    for k,v in train_metrics.items():
        print(f"{k:<15}: {v:.4f}")

    print("\nTesting Metrics")
    for k,v in test_metrics.items():
        print(f"{k:<15}: {v:.4f}")

    print("\nResults saved to:",SAVE_DIR)

if __name__=="__main__":
    main()