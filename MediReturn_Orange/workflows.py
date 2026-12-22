"""Generate Orange workflow XML, with portable File widget settings."""
from pathlib import Path
import base64
import pickle
import sys
import types
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
# The workflow format stores RecentPath objects in pickle. Generate only our own
# data-only settings, using the documented class name even without Qt installed.
MODULE = 'orangewidget.utils.filedialogs'

def recent(path):
    try:
        from orangewidget.utils.filedialogs import RecentPath
    except ImportError:
        for module in ['orangewidget', 'orangewidget.utils', MODULE]:
            if module not in sys.modules:
                sys.modules[module] = types.ModuleType(module)
        mod = sys.modules[MODULE]
        if not hasattr(mod, 'RecentPath'):
            def init(self, abspath='', prefix=None, relpath='', title='', sheet='', file_format=None):
                self.__dict__.update(abspath=abspath, prefix=prefix, relpath=relpath, title=title, sheet=sheet, file_format=file_format)
            mod.RecentPath = type('RecentPath', (), {'__module__': MODULE, '__init__': init})
        cls = mod.RecentPath
        obj = cls()
        obj.__dict__.update(abspath=path.as_posix(), prefix='basedir',
                            relpath=path.relative_to(HERE).as_posix(),
                            title='', sheet='', file_format=None)
        return obj
    return RecentPath(path.as_posix(), 'basedir', path.relative_to(HERE).as_posix())

RF = dict(n_estimators=40, use_random_state=True, use_max_depth=True,
          max_depth=8, use_min_samples_split=True, min_samples_split=20,
          class_weight=False, auto_apply=True)
TREE = dict(limit_depth=True, max_depth=6, limit_min_leaf=True, min_leaf=20,
            limit_min_internal=True, min_internal=40, auto_apply=True)

class Workflow:
    def __init__(self, title, description):
        self.root = ET.Element('scheme', version='2.0', title=title, description=description)
        self.nodes = ET.SubElement(self.root, 'nodes')
        self.links = ET.SubElement(self.root, 'links')
        self.annotations = ET.SubElement(self.root, 'annotations')
        ET.SubElement(self.root, 'thumbnail')
        self.props = ET.SubElement(self.root, 'node_properties')
    def node(self, name, qual, title, x, y, settings=None, binary=False, project='Orange3'):
        i = str(len(self.nodes))
        ET.SubElement(self.nodes, 'node', id=i, name=name, qualified_name=qual,
                      project_name=project, version='', title=title, position=f'({x}.0, {y}.0)')
        if settings is not None:
            p = ET.SubElement(self.props, 'properties', node_id=i, format='pickle' if binary else 'literal')
            p.text = base64.b64encode(pickle.dumps(settings, protocol=4)).decode() if binary else repr(settings)
        return i
    def file(self, filename, title, x, y):
        p = recent(HERE / 'data' / filename)
        return self.node('File','Orange.widgets.data.owfile.OWFile',title,x,y,
                         {'source':0,'recent_paths':[p],'active_path':p,'__version__':1},True)
    def link(self, src,dst,out,inp):
        ET.SubElement(self.links,'link',id=str(len(self.links)),source_node_id=src,
                      sink_node_id=dst,source_channel=out,sink_channel=inp,enabled='true')
    def note(self, text, x,y,w=450,h=50):
        e=ET.SubElement(self.annotations,'text',id=str(len(self.annotations)),type='text/plain',
                       rect=f'({x}.0, {y}.0, {w}.0, {h}.0)', **{'font-family':'Arial','font-size':'13'})
        e.text=text
    def save(self, file):
        ET.indent(self.root, space='  ')
        ET.ElementTree(self.root).write(HERE/file,encoding='utf-8',xml_declaration=True)

def make(task):
    cls=task=='classification'
    title='Réhospitalisation à 30 jours' if cls else 'Durée de séjour à l’admission'
    w=Workflow('MediReturn AI — '+title,'Validation séparée par patient. Prototype académique non validé cliniquement.')
    a=w.file(f'{task}_train.tab.gz','Entraînement',100,150)
    b=w.file(f'{task}_validation.tab.gz','Validation (pas test final)',100,280)
    score=w.node('Test and Score','Orange.widgets.evaluate.owtestandscore.OWTestAndScore','Comparaison — validation',480,220,{'resampling':5,'__version__':4})
    w.link(a,score,'Data','Data'); w.link(b,score,'Data','Test Data')
    learners=[('Random Forest','owrandomforest.OWRandomForest',RF),('Tree','owtree.OWTreeLearner',TREE)]
    learners.append(('Logistic Regression','owlogisticregression.OWLogisticRegression',{'__version__':2,'penalty_type':1,'C_index':61,'auto_apply':True}) if cls else ('Linear Regression','owlinearregression.OWLinearRegression',{'reg_type':0,'fit_intercept':True,'auto_apply':True}))
    for i,(name,qual,settings) in enumerate(learners):
        n=w.node(name,'Orange.widgets.model.'+qual,name,290,390+i*95,settings)
        w.link(n,score,'Learner','Learner')
    if cls:
        cm=w.node('Confusion Matrix','Orange.widgets.evaluate.owconfusionmatrix.OWConfusionMatrix','Matrice de confusion',730,150)
        roc=w.node('ROC Analysis','Orange.widgets.evaluate.owrocanalysis.OWROCAnalysis','Courbes ROC',730,300)
        w.link(score,cm,'Evaluation Results','Evaluation Results'); w.link(score,roc,'Evaluation Results','Evaluation Results')
    tab=w.node('Data Table','Orange.widgets.data.owtable.OWTable','Prédictions sur validation',730,450)
    w.link(score,tab,'Predictions','Data')
    w.note('MediReturn AI | '+title,45,25,620)
    w.note('Les entrées Data / Test Data correspondent à train / validation. Aucun accès au test final.',45,70,850)
    w.save(task+'.ows')

def explain():
    w=Workflow('MediReturn AI — Orange Explain','Explication SHAP du candidat Random Forest Orange, pas du modèle MLflow de référence.')
    a=w.file('classification_train.tab.gz','Entraînement',100,160)
    b=w.file('classification_explain.tab.gz','Validation — 250 séjours',100,350)
    rf=w.node('Random Forest','Orange.widgets.model.owrandomforest.OWRandomForest','Random Forest — candidat',320,160,RF)
    ex=w.node('Explain Model','orangecontrib.explain.widgets.owexplainmodel.OWExplainModel','Contributions SHAP',550,250,project='Orange3-Explain')
    table=w.node('Data Table','Orange.widgets.data.owtable.OWTable','Importance des variables',780,250)
    w.link(a,rf,'Data','Data'); w.link(rf,ex,'Model','Model'); w.link(b,ex,'Data','Data'); w.link(ex,table,'Scores','Data')
    w.note('Explicabilité du modèle candidat Orange — sélectionner la classe 1 dans Explain Model.',40,40,850)
    w.note('Échantillon de validation déterministe. Les contributions ne prouvent pas une causalité.',40,85,850)
    w.save('explicabilite.ows')

if __name__=='__main__':
    make('classification'); make('regression'); explain()
    print('3 workflows Orange generes.')


def combine():
    import ast
    w = Workflow('MediReturn AI — Orange complet', 'Classification, régression et explicabilité. Validation séparée ; test final réservé.')
    for filename, dx, dy, label in [('classification.ows',0,0,'Classification'),('regression.ows',950,0,'Régression'),('explicabilite.ows',0,710,'Explain')]:
        source = ET.parse(HERE / filename).getroot()
        mapping = {}
        for node in source.find('nodes'):
            a = dict(node.attrib)
            old = a['id']; a['id'] = str(len(w.nodes)); mapping[old] = a['id']
            x,y = ast.literal_eval(a['position']); a['position'] = str((x+dx,y+dy))
            if a['name'] in ('File','Test and Score'):
                a['title'] = label + ' — ' + a['title']
            ET.SubElement(w.nodes,'node',a)
        for link in source.find('links'):
            a=dict(link.attrib); a['id']=str(len(w.links)); a['source_node_id']=mapping[a['source_node_id']]; a['sink_node_id']=mapping[a['sink_node_id']]
            ET.SubElement(w.links,'link',a)
        for note in source.find('annotations'):
            a=dict(note.attrib); a['id']=str(len(w.annotations)); x,y,ww,hh=ast.literal_eval(a['rect']); a['rect']=str((x+dx,y+dy,ww,hh))
            ET.SubElement(w.annotations,note.tag,a).text=note.text
        for prop in source.find('node_properties'):
            a=dict(prop.attrib); a['node_id']=mapping[a['node_id']]; ET.SubElement(w.props,prop.tag,a).text=prop.text
    w.save('MediReturn_Orange_Complet.ows')
