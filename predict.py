import argparse
import pandas as pd
import torch
from models import URLCNN, LogGRU, encode, scores, tokens

def main():
    parser = argparse.ArgumentParser(description='Score URLs or HDFS event sequences from a CSV file.')
    parser.add_argument('input'); parser.add_argument('output')
    args = parser.parse_args()
    frame = pd.read_csv(args.input, keep_default_na=False)
    columns = {str(c).lower(): c for c in frame.columns}
    if ('url' in columns) == ('events' in columns):
        parser.error('Input must contain exactly one of the columns url or events.')
    kind = 'url' if 'url' in columns else 'events'
    from pathlib import Path
    path = Path(__file__).resolve().parent / 'artifacts' / ('url_cnn.pt' if kind == 'url' else 'log_gru.pt')
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['kind'] != kind: raise ValueError('Checkpoint type does not match input')
    model = (URLCNN if kind == 'url' else LogGRU)(len(checkpoint['vocab']) + 2)
    model.load_state_dict(checkpoint['state_dict'])
    sequences = [list(str(v)) if kind == 'url' else tokens(v) for v in frame[columns[kind]]]
    if kind == 'events' and any(not s for s in sequences):
        parser.error('Each events value must contain at least one event ID, such as E5 E22.')
    frame['score'] = scores(model, encode(sequences, checkpoint['vocab'], checkpoint['length']))
    frame['alert'] = (frame['score'] >= checkpoint['threshold']).astype(int)
    frame.to_csv(args.output, index=False)
    print(f'Saved {len(frame)} predictions to {args.output}; threshold={checkpoint["threshold"]:.6f}')

if __name__ == '__main__': main()
