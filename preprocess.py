import os
import re
import unicodedata
import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH="Data/raw/dataset.csv"
SAVE_DIR="Data/preprocessed"
TEST_SIZE=0.30
RANDOM_STATE=42

os.makedirs(SAVE_DIR,exist_ok=True)

URL_PATTERN=r"https?://\S+|www\.\S+"
TIMESTAMP_PATTERN=r"^\[?\d{1,2}[/-]\d{1,2}[/-]\d{2,4},?\s*\d{1,2}:\d{2}(?:\s?[APMapm]{2})?\]?\s*-?\s*"
SYSTEM_PATTERNS=[
    r".*created group.*",
    r".*added.*",
    r".*removed.*",
    r".*joined using.*",
    r".*changed the subject.*",
    r".*changed this group's icon.*",
    r".*security code.*",
    r".*messages and calls are end-to-end encrypted.*"
]

def remove_timestamp(text):
    return re.sub(TIMESTAMP_PATTERN,"",text)

def remove_urls(text):
    return re.sub(URL_PATTERN,"",text)

def normalize_unicode(text):
    return unicodedata.normalize("NFKC",text)

def remove_system_message(text):
    t=text.lower()
    for p in SYSTEM_PATTERNS:
        if re.fullmatch(p,t):
            return ""
    return text

def extract_speaker(text):
    if ":" in text:
        speaker,message=text.split(":",1)
        speaker=speaker.strip()
        message=message.strip()
        if 0<len(speaker)<40:
            return f"[{speaker}] {message}"
    return text.strip()

def clean_text(text):
    text=str(text)
    text=remove_timestamp(text)
    text=remove_urls(text)
    text=normalize_unicode(text)
    text=remove_system_message(text)
    text=extract_speaker(text)
    text=re.sub(r"\s+"," ",text).strip()
    return text

df=pd.read_csv(DATA_PATH)

text_col="message" if "message" in df.columns else "text"
label_col="label"

df=df[[text_col,label_col]].copy()
df[text_col]=df[text_col].astype(str).apply(clean_text)
df=df[df[text_col]!=""]
df=df.drop_duplicates().reset_index(drop=True)

train_df,test_df=train_test_split(
    df,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=df[label_col]
)

train_df.to_csv(
    os.path.join(SAVE_DIR,"train.csv"),
    index=False
)

test_df.to_csv(
    os.path.join(SAVE_DIR,"test.csv"),
    index=False
)

print(f"Total Samples : {len(df)}")
print(f"Training      : {len(train_df)}")
print(f"Testing       : {len(test_df)}")
print("Preprocessing Completed")