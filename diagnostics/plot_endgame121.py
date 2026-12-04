"""从冻结确认结果绘制中盘、残局三类概率误差。"""
import json
from pathlib import Path
from diagnostics.plot_style_zh import configure


def main():
    configure('新局面确认胜和负预测误差越低越好原始搜索进度校正中盘残局整局候选')
    from matplotlib import pyplot as plt
    folder=Path('docs/experiments/endgame121_20261204')
    results=json.loads((folder/'confirmation.json').read_text())['results']
    fig,axes=plt.subplots(1,2,figsize=(8,3.7),sharey=True)
    for ax,name in zip(axes,('原根','候选')):
        for i,stage in enumerate(('中盘','残局')):
            for j,(value,color) in enumerate(zip(results[name]['metrics'][stage],('#8c9aab','#286f69'))):
                x=i+(j-.5)*.36
                ax.bar(x,value,width=.32,color=color,label=('原始搜索','进度校正')[j] if i==0 else None)
                ax.text(x,value+.012,f'{value:.3f}',ha='center',fontsize=9)
        ax.set_xticks([0,1],['中盘','残局'])
        ax.set_title('当前局面' if name=='原根' else '候选走法')
        ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('胜和负预测误差（越低越好）')
    axes[0].set_ylim(0,.68)
    axes[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(folder/'新局面胜率误差.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    main()
