import pandas as pd
from transformers import pipeline
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

# 1. 加载模型
classifier = pipeline("text-classification", model="./amazon_model")

# 2. 准备数据
df = pd.read_csv(r'C:\Users\Lenovo\Desktop\数据挖掘\实验一\amazon-reviews\train_part_2.csv', header=None)
df = df.rename(columns={0: 'label', 1: 'text'})[['label', 'text']]
df['text'] = df['text'].astype(str).fillna('')
df = df[df['text'].str.strip() != '']
df['label'] = df['label'].replace({2: 1, 1: 0})
df = df.sample(n=1000, random_state=42)

# 3. 预测
texts = df['text'].tolist()[:200]  # 只测200条
true_labels = df['label'].values[:200]

results = classifier(texts)
predictions = [1 if r['label'] == 'LABEL_1' else 0 for r in results]

# 4. 计算指标
acc = accuracy_score(true_labels, predictions)
f1 = f1_score(true_labels, predictions)
cm = confusion_matrix(true_labels, predictions)

print(f"准确率: {acc:.4f}")
print(f"F1-score: {f1:.4f}")
print("混淆矩阵:")
print(cm)