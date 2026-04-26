
import torch, torch.nn as nn

class BaseRNNCls(nn.Module):
    def __init__(self, cell='RNN', in_dim=60, hidden=128, layers=2, bidir=False, p=0.3, nclass=30):
        super().__init__()
        RNN = {'RNN': nn.RNN, 'LSTM': nn.LSTM, 'GRU': nn.GRU}[cell]
        self.rnn = RNN(input_size=in_dim, hidden_size=hidden, num_layers=layers,
                       batch_first=True, bidirectional=bidir, dropout=p if layers>1 else 0.0)
        out_dim = hidden*(2 if bidir else 1)
        self.drop = nn.Dropout(p)
        self.fc = nn.Linear(out_dim, nclass)

    def forward(self, x, lengths):
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True)
        idx = (lengths-1).clamp(min=0).unsqueeze(1).unsqueeze(2).expand(-1,1,out.size(2))
        last = out.gather(1, idx).squeeze(1)
        return self.fc(self.drop(last))

def make_model(kind, in_dim=60, hidden=128, layers=2, dropout=0.3, nclass=30):
    if kind == 'RNN':   return BaseRNNCls('RNN', in_dim, hidden, layers, False, dropout, nclass)
    if kind == 'LSTM':  return BaseRNNCls('LSTM', in_dim, hidden, layers, False, dropout, nclass)
    if kind == 'GRU':   return BaseRNNCls('GRU', in_dim, hidden, layers, False, dropout, nclass)
    if kind == 'BiLSTM':return BaseRNNCls('LSTM', in_dim, hidden, layers, True,  dropout, nclass)
    raise ValueError(kind)
