"""Validation only. Native estimator decisions, no threshold tuning."""
from time import perf_counter
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn import metrics as m
from sklearn.calibration import calibration_curve
from threadpoolctl import threadpool_limits
from src.phase02 import A, B, OUT, PRIVATE, P, dataset, read, write

plt.rcParams.update({"axes.spines.top":False,"axes.spines.right":False,
                      "axes.titleweight":"bold","axes.titlecolor":"#123654",
                      "axes.grid":True,"grid.alpha":.18,"axes.axisbelow":True})
LABELS = ["Témoin","Logistique","Logistique pondérée","Arbre","Forêt","Arbres extrêmes","Boosting"]
GREEN = "#087f75"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT/f"{name}.png",dpi=160,bbox_inches="tight")
    plt.close(fig)


def classify(y, pred, prob):
    tn,fp,fn,tp = m.confusion_matrix(y,pred).ravel()
    return [m.average_precision_score(y,prob),m.recall_score(y,pred),m.f1_score(y,pred),
            m.brier_score_loss(y,prob),m.accuracy_score(y,pred),m.balanced_accuracy_score(y,pred),
            m.precision_score(y,pred,zero_division=0),m.f1_score(y,pred,average="macro"),
            m.roc_auc_score(y,prob),int(tn),int(fp),int(fn),int(tp)]


def classification_charts(y, predictions):
    fig,axes = plt.subplots(2,4,figsize=(15,8))
    curves = [plt.subplots(figsize=(8,6)) for _ in range(3)]
    for ax,label,(_, (pred,p)) in zip(axes.flat,LABELS,predictions.items()):
        m.ConfusionMatrixDisplay.from_predictions(y,pred,ax=ax,colorbar=False,cmap="Blues",
                                                   display_labels=["Non","Oui"],values_format="d")
        ax.set(title=label,xlabel="Prédiction",ylabel="Observation")
        ax.grid(False)
        fpr,tpr,_ = m.roc_curve(y,p)
        precision,recall,_ = m.precision_recall_curve(y,p)
        observed,estimated = calibration_curve(y,p,n_bins=10,strategy="quantile")
        curves[0][1].plot(fpr,tpr,label=label)
        curves[1][1].plot(recall,precision,label=label)
        curves[2][1].plot(estimated,observed,"o-",label=label)
    axes.flat[-1].axis("off")
    fig.suptitle("Réadmission · matrices de confusion en validation")
    save(fig,"confusion")
    for (fig,ax),name,title,xlabel,ylabel in zip(curves,["roc","pr","fiabilite"],
        ["Courbes ROC","Précision et rappel","Fiabilité des probabilités"],
        ["Taux de faux positifs","Rappel","Probabilité moyenne estimée"],
        ["Sensibilité","Précision","Fréquence observée"]):
        if name=="pr":
            ax.axhline(y.mean(),ls="--",color="grey")
        else:
            limit = 1 if name=="roc" else ax.get_xlim()[1]
            ax.plot([0,limit],[0,limit],"--",color="grey")
        ax.set(title=title+" · validation",xlabel=xlabel,ylabel=ylabel)
        ax.legend(fontsize=9)
        save(fig,name)


def regression_charts(y,p):
    fig,ax = plt.subplots(figsize=(8,5))
    h = ax.hexbin(y,p,gridsize=32,bins="log",mincnt=1,cmap="viridis")
    fig.colorbar(h,ax=ax,label="Nombre de séjours")
    ax.plot([1,14],[1,14],"--",color=GREEN)
    ax.set(title="Durée de séjour · validation",xlabel="Durée réelle (jours)",ylabel="Durée prédite (jours)")
    save(fig,"durees")
    for values,name,title in [(y-p,"residus","Résidus (durée réelle moins prédiction)"),
                              (abs(y-p),"erreurs","Erreurs absolues")]:
        fig,ax = plt.subplots(figsize=(8,5))
        ax.hist(values,bins=45,color=GREEN,edgecolor="white")
        ax.set(title=title+" · validation",xlabel="Jours",ylabel="Nombre de séjours")
        save(fig,name)


def evaluate(task):
    x,y = dataset(task,"validation")
    times = read(PRIVATE/f"{task}_times.json")
    metrics, predictions = {}, {}
    frame = pd.DataFrame({"target":y})
    for name in P[task]:
        pipe = joblib.load(PRIVATE/f"{name}.joblib")
        start = perf_counter()
        pred = pipe.predict(x)
        elapsed = perf_counter()-start
        frame[name] = pred
        if task==A:
            prob = pipe.predict_proba(x)[:,1]
            frame[name+"_prob"] = prob
            predictions[name] = pred,prob
            scores = classify(y,pred,prob)
        else:
            scores = [m.mean_absolute_error(y,pred),m.root_mean_squared_error(y,pred),
                      m.r2_score(y,pred),m.median_absolute_error(y,pred)]
        metrics[name] = dict(zip(P["metrics"][task],scores,strict=True),
                             fit_s=times[name],predict_us_row=elapsed*1e6/len(x))
    frame.to_csv(PRIVATE/f"{task}_validation.csv",index=False)
    write(OUT/f"{task}.json",metrics)
    table = pd.DataFrame(metrics).T
    table.to_csv(OUT/f"{task}.csv",index_label="model")
    if task==A:
        best = table.sort_values(["average_precision","recall","f1","brier"],
                                 ascending=[False,False,False,True]).index[0]
        classification_charts(y,predictions)
        labels,title = LABELS,"Précision moyenne · validation"
    else:
        best = table.mae.idxmin()
        regression_charts(y,frame[best])
        labels,title = ["Témoin","Ridge",*LABELS[3:]],"Erreur absolue moyenne en jours · validation"
    fig,ax = plt.subplots(figsize=(9,5))
    bars = ax.barh(labels,table.iloc[:,0],color=[GREEN if k==best else "#305579" for k in table.index])
    ax.bar_label(bars,fmt="%.4f",padding=4)
    ax.set_title(title)
    ax.margins(x=.15)
    save(fig,task)
    return best


if __name__ == "__main__":
    with threadpool_limits(P["threads"]):
        write(OUT/"selection.json",{task:evaluate(task) for task in (A,B)})
