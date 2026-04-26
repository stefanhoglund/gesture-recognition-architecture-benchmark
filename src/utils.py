
import numpy as np, torch

def compute_norm_stats(paths):
    xs = []
    for p in paths:
        a = np.loadtxt(p, dtype=np.float32)
        xs.append(a)
    X = np.concatenate(xs, axis=0)  # (sum_T, C)
    mu = X.mean(axis=0); sd = X.std(axis=0)
    return {'mean': mu, 'std': sd}

def cm_to_fig(cm, labels, out_png):
    import matplotlib.pyplot as plt
    import numpy as np
    fig = plt.figure()
    ax = fig.add_subplot(111)
    im = ax.imshow(cm, interpolation='nearest')
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=90)
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)

def bar_plot(values, labels, title, out_png):
    import matplotlib.pyplot as plt
    import numpy as np
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.bar(range(len(values)), values)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=90)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)

def scatter_2d(X2, y, labels, out_png):
    import matplotlib.pyplot as plt
    fig = plt.figure()
    ax = fig.add_subplot(111)
    ax.scatter(X2[:,0], X2[:,1], s=6)
    fig.tight_layout()
    fig.savefig(out_png, dpi=160)
    plt.close(fig)
