"""绘制保留棋位的胜率头在新开发来源上的逐盘误差。"""
import json
from pathlib import Path
from diagnostics.plot_style_zh import configure


def main():
    folder = Path('docs/experiments/spatial121_wdl_r1')
    result = json.loads((folder / 'result.json').read_text())
    configure('直接预测全程末段父网络棋位胜率头三类误差越低越好')
    from matplotlib import pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    names = list(result['metrics'])
    for i, name in enumerate(names):
        for j, value in enumerate(result['metrics'][name]):
            x = i + (j-.5)*.36
            ax.bar(x, value, width=.32, color=['#8795a5','#26766a'][j],
                   label=['父网络','棋位胜率头'][j] if i == 0 else None)
            ax.text(x, value+.008, f'{value:.3f}', ha='center', fontsize=9)
    ax.set_xticks(range(len(names)), names)
    ax.set_ylabel('三类预测误差（越低越好）')
    ax.set_ylim(0, max(max(v) for v in result['metrics'].values())*1.28)
    ax.legend(frameon=False, ncol=2)
    ax.spines[['top','right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(folder / '胜率误差.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
