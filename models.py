import copy, random, re
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score, f1_score, confusion_matrix

SEED = 42

def seed():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(min(4, torch.get_num_threads()))

def tokens(value):
    if isinstance(value, list): return value
    return re.findall(r'E\d+', str(value))

def vocabulary(sequences):
    return {item: i + 2 for i, item in enumerate(sorted({item for seq in sequences for item in seq}))}

def encode(sequences, vocab, length):
    out = np.zeros((len(sequences), length), dtype=np.int64)
    for i, seq in enumerate(sequences):
        values = [vocab.get(x, 1) for x in seq[:length]]
        if not values: values = [1]
        out[i, :len(values)] = values
    return torch.from_numpy(out)

class URLCNN(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 32, padding_idx=0)
        self.conv = nn.Conv1d(32, 128, kernel_size=5)
        self.dropout = nn.Dropout(0.3)
        self.output = nn.Linear(128, 1)
    def forward(self, x):
        h = torch.relu(self.conv(self.embedding(x).transpose(1, 2)))
        return self.output(self.dropout(h.amax(dim=2))).squeeze(1)

class LogGRU(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 16, padding_idx=0)
        self.gru = nn.GRU(16, 64, batch_first=True)
        self.output = nn.Linear(64, 1)
    def forward(self, x):
        lengths = (x != 0).sum(dim=1).cpu()
        packed = pack_padded_sequence(self.embedding(x), lengths, batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.output(hidden[-1]).squeeze(1)

def scores(model, x):
    model.eval(); result = []
    with torch.no_grad():
        for (batch,) in DataLoader(TensorDataset(x), batch_size=512):
            result.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(result)

def threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-15)
    return float(thresholds[np.argmax(f1)])

def metrics(y, p, cutoff):
    pred = p >= cutoff
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'PR-AUC': average_precision_score(y, p), 'F1': f1_score(y, pred, zero_division=0),
            'precision': precision_score(y, pred, zero_division=0), 'recall': recall_score(y, pred, zero_division=0),
            'FPR': fp / (fp + tn) if fp + tn else float('nan'), 'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp}

def train(model, x_train, y_train, x_val, y_val):
    seed(); y_train = np.asarray(y_train, dtype=np.float32); y_val = np.asarray(y_val)
    loader = DataLoader(TensorDataset(x_train, torch.tensor(y_train)), batch_size=256, shuffle=True)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y_train)-y_train.sum())/y_train.sum()))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best = -1; stale = 0; history = []
    for epoch in range(1, 11):
        model.train(); total = 0
        for x, y in loader:
            optimizer.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); optimizer.step()
            total += loss.item() * len(y)
        ap = average_precision_score(y_val, scores(model, x_val))
        history.append({'epoch': epoch, 'train_loss': total / len(y_train), 'validation_PR_AUC': ap})
        print(f'epoch {epoch}: loss={total/len(y_train):.4f}, validation PR-AUC={ap:.4f}', flush=True)
        if ap > best:
            best, state, stale = ap, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= 2: break
    model.load_state_dict(state)
    return history

def save_checkpoint(path, model, vocab, length, cutoff, kind):
    Path(path).parent.mkdir(exist_ok=True)
    torch.save({'kind': kind, 'vocab': vocab, 'length': int(length), 'threshold': float(cutoff), 'state_dict': model.state_dict()}, path)
