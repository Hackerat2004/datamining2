import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, DataCollatorWithPadding
from sklearn.metrics import accuracy_score, f1_score
import numpy as np
import torch

# GPU检查
device = "cuda" if torch.cuda.is_available() else "cpu"
batch_size = 16 if device == "cuda" else 8  # 减小批次，处理大数据
print(f"设备: {device}, 批次大小: {batch_size}")

# 1. 加载数据
df = pd.read_csv(r'C:\Users\Lenovo\Desktop\数据挖掘\实验一\amazon-reviews\train_part_2.csv', header=None)

# 重命名列
df = df.rename(columns={0: 'label', 1: 'text'})
df = df[['label', 'text']]

# 关键：清理数据！
df['text'] = df['text'].astype(str).fillna('')  # 填充NaN
df = df[df['text'].str.strip() != '']  # 移除空文本
df = df.dropna(subset=['text', 'label'])  # 移除其他NaN

# 标签转换
df['label'] = df['label'].replace({2: 1, 1: 0})

# 数据太多，采样一部分（可选）
if len(df) > 50000:
    print(f"数据太多({len(df)}条)，采样50000条")
    df = df.sample(n=50000, random_state=42)

print(f"数据量: {len(df)}条, 标签分布: {dict(df['label'].value_counts())}")

# 2. 加载英文BERT模型
model_name = "bert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
model.to(device)

# 3. 数据准备
from datasets import Dataset
dataset = Dataset.from_pandas(df).train_test_split(test_size=0.2, seed=42)

def preprocess(examples):
    # 确保文本是字符串
    texts = [str(text) for text in examples['text']]
    return tokenizer(texts, truncation=True, padding=True, max_length=128)

tokenized_data = dataset.map(preprocess, batched=True)

# 4. 训练
training_args = TrainingArguments(
    output_dir='./amazon_model',
    learning_rate=2e-5,
    per_device_train_batch_size=batch_size,
    per_device_eval_batch_size=batch_size*2,
    num_train_epochs=3,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
)

def compute_metrics(p):
    preds = np.argmax(p.predictions, axis=1)
    return {
        'accuracy': accuracy_score(p.label_ids, preds),
        'f1': f1_score(p.label_ids, preds, average='weighted')
    }

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_data['train'],
    eval_dataset=tokenized_data['test'],
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
)

print("开始训练...")
trainer.train()
trainer.save_model('./amazon_model')

# 5. 测试
test_texts = [
    "This product is amazing!",
    "Worst purchase ever.",
]

def predict(text):
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0]
    return "正面" if torch.argmax(probs).item() == 1 else "负面"

print("\n测试:")
for text in test_texts:
    print(f"'{text[:30]}...' → {predict(text)}")