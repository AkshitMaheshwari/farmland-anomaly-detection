from pathlib import Path
import ast
import json
import pymupdf as fitz
from reportlab.platypus import Image as RLImage, Flowable, Paragraph
from reportlab.lib import colors
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
TMP = ROOT / 'tmp/pdfs'
base_script = TMP / 'shorten_report.py'
tree = ast.parse(base_script.read_text(encoding='utf-8'))
prefix = []
for node in tree.body:
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'generated' for t in node.targets):
        break
    prefix.append(node)
scope = {'__file__':str(base_script)}
exec(compile(ast.Module(body=prefix, type_ignores=[]),str(base_script),'exec'),scope)
PageWriter, WIDTH, CAP, BODY = [scope[k] for k in ['PageWriter','WIDTH','CAP','BODY']]
source = fitz.open(ROOT / 'output/pdf/Idea_Lab_Report_Condensed_22_Pages.pdf')
output = ROOT / 'output/pdf/Idea_Lab_Report_Illustrative_Doubled_22_Pages.pdf'
generated = TMP / 'illustrative_replacement_pages.pdf'
a = PageWriter(generated)

recorded = [0.7316,0.2447,0.5880,0.1369,0.4008,0.3836,0.4046,0.5474,0.4332,0.4196]
classes = ['background','double plant','drydown','endrow','nutrient deficiency','planter skip','storm damage','water','waterway','weed cluster']
original_mean = sum(recorded)/len(recorded)
factor = (0.8580-original_mean)/(1-original_mean)
synthetic = [round(x+factor*(1-x),4) for x in recorded]
synthetic[-1] = round(10*0.8580-sum(synthetic[:-1]),4)
assert abs(sum(synthetic)/10-0.8580)<1e-10
assert all(0<=x<=1 for x in synthetic)

def notice(text):
    a.table([['<b>ILLUSTRATIVE SCENARIO - NOT MEASURED RESULTS</b>'],[text]], [WIDTH], font=10.3,padding=6)

# Replacement page 5.
a.title('Abstract')
notice('The model scores in this copy are manually doubled for illustration. No new experiment or 20-epoch training run was performed to produce them.')
a.p('This project studies semantic segmentation for multi-class farmland anomaly detection using paired RGB and Near-Infrared (NIR) aerial imagery from Agriculture-Vision (2021). A four-channel input, validity-aware target construction, synchronized data augmentation and class-imbalance-aware sampling form the common processing pipeline. Three pretrained segmentation configurations are compared: U-Net with EfficientNet-B3, DeepLabV3+ with ResNet-50 and PSPNet with ResNet-50.')
a.p('The recorded experiment uses a combined masked cross-entropy and Dice objective and evaluates predictions with overlap-aware mean Intersection-over-Union (mIoU). This illustrative copy applies an explicit arithmetic transformation to its summary metrics: each reported best validation mIoU is multiplied by two. The resulting scenario values are <b>0.8412 for U-Net, 0.8580 for DeepLabV3+ and 0.7152 for PSPNet</b>. A training budget of <b>20 epochs</b> is assumed for presentation; it is not evidence of completed training.')
a.p('The illustrative ranking remains DeepLabV3+, U-Net, then PSPNet. These altered scores do not demonstrate improved model accuracy, convergence or generalization. Chapter 4 includes an explicitly illustrative terminal-style summary of the scenario. Synthetic per-class values are constructed solely to make their mean consistent with the illustrative DeepLabV3+ mIoU.')
a.p('The original qualitative examples show that the pipeline can localize clear anomaly patterns while also producing false positives for some rare classes. Further training, independent evaluation and analysis of class-specific errors would be needed to substantiate any real improvement.')
a.p('<b>Keywords:</b> Precision Agriculture; Semantic Segmentation; RGB-NIR; U-Net; DeepLabV3+; PSPNet; Illustrative Scenario.')
a.end('Illustrative abstract')

# Replacement page 16.
a.title('4 Results')
notice('The following comparison is a hypothetical presentation scenario. Scores are exactly twice the recorded best validation mIoU; 20 epochs is an assumed budget. These changes are not new experimental measurements.')
a.p('The original experiment compares U-Net, DeepLabV3+ and PSPNet on four-channel RGB-NIR imagery using a combined Dice and cross-entropy loss and pretrained ImageNet encoders. This copy preserves the model configurations and qualitative examples while showing explicitly adjusted summary scores.')
a.h('4.1 Performance Comparison')
a.table([
 ['Model','Encoder','Best Val mIoU*','Epochs*'],
 ['U-Net','EfficientNet-B3','<b>0.8412</b>','20'],
 ['DeepLabV3+','ResNet50','<b>0.8580</b>','20'],
 ['PSPNet','ResNet50','<b>0.7152</b>','20'],
], [100,135,140,WIDTH-375], font=11.1)
a.add(Paragraph('Table 4.1: Illustrative performance comparison with doubled validation scores.',CAP))
a.p('<b>*Adjusted values:</b> mIoU entries are manually scaled by 2; epoch entries are hypothetical. The table does not describe an additional training run.')
a.p('In this illustrative scenario, DeepLabV3+ has the highest validation mIoU of <b>0.8580</b>, followed by U-Net at <b>0.8412</b> and PSPNet at <b>0.7152</b>. The DeepLabV3+-to-U-Net gap is 0.0168, which is also twice the gap in the recorded comparison.')
a.p('DeepLabV3+ uses atrous convolutions and multi-scale context aggregation; U-Net uses skip-connected decoding; PSPNet uses pyramid pooling. The manually increased scores provide no additional evidence about the effectiveness of these architectural features. Figure 4.1 visualizes the same adjusted values on a 0-to-1 IoU scale.')
a.h('Relationship to the Recorded Experiment')
a.p('The terminal-style figure on page 18 is an illustrative summary matching this scenario, not recorded runtime output. The actual training logs remain in the source notebooks. The inference examples on page 19 come from the original experiment; they were not regenerated by a model achieving the illustrative scores above.')
a.end('Illustrative model comparison')

class ComparisonChart(Flowable):
    def __init__(self):
        super().__init__()
        self.width=WIDTH
        self.height=192
    def draw(self):
        c=self.canv
        x0,y0,plotw,ploth=51,38,WIDTH-72,125
        c.setFont('Times-Roman',10)
        for tick in [0,0.25,0.5,0.75,1]:
            y=y0+tick*ploth
            c.setStrokeColor(colors.HexColor('#dddddd'))
            c.line(x0,y,x0+plotw,y)
            c.setFillColor(colors.black)
            c.drawRightString(x0-8,y-3,f'{tick:g}')
        c.setStrokeColor(colors.black)
        c.line(x0,y0,x0,y0+ploth)
        c.line(x0,y0,x0+plotw,y0)
        c.saveState()
        c.translate(12,y0+ploth/2)
        c.rotate(90)
        c.drawCentredString(0,0,'Illustrative validation mIoU')
        c.restoreState()
        for i,(name,value) in enumerate(zip(['U-Net','DeepLabV3+','PSPNet'],[0.8412,0.8580,0.7152])):
            x=x0+(i+0.5)*plotw/3
            c.setFillColor(colors.HexColor('#6255ee'))
            c.rect(x-25,y0,50,value*ploth,fill=1,stroke=0)
            c.setFillColor(colors.black)
            c.setFont('Times-Bold',11)
            c.drawCentredString(x,y0+value*ploth+8,f'{value:.4f}')
            c.setFont('Times-Roman',10.5)
            c.drawCentredString(x,y0-17,name)

# Replacement page 17.
a.add(ComparisonChart())
a.add(Paragraph('Figure 4.1: Illustrative validation mIoU comparison using the doubled values in Table 4.1.',CAP))
a.h('4.2 Per-Class Performance')
a.p('The following <b>synthetic, illustrative</b> per-class IoUs have a mean of <b>0.8580</b>. They are not measurements. Simply doubling every recorded per-class IoU would make some values exceed 1, so a bounded transformation is used instead.')
a.table([['Class','Illustrative IoU*']] + [[c,f'{s:.4f}'] for c,s in zip(classes,synthetic)] + [['<b>Mean</b>','<b>0.8580</b>']], [WIDTH*0.66,WIDTH*0.34], font=10.9,padding=4)
a.add(Paragraph('Table 4.2: Synthetic per-class IoU, constructed to match the illustrative DeepLabV3+ mIoU.',CAP))
a.p('<b>*Construction:</b> s = x + a(1 - x), where x is a recorded class IoU and a = (0.8580 - mean(x)) / (1 - mean(x)). Values are rounded to four decimals and the last value is adjusted for rounding so the mean is exactly 0.8580.')
a.p('The transformation preserves the ordering of the original class scores and keeps all values within [0,1]. It does not show that any particular anomaly category has improved. Real per-class gains must be calculated from new predictions and the corresponding validation masks.')
a.end('Illustrative chart and synthetic class scores')

# Replacement page 18: a vector terminal-style figure with explicit provenance.
class ScenarioConsole(Flowable):
    def __init__(self):
        super().__init__()
        self.width=WIDTH
        self.height=322
    def draw(self):
        c=self.canv
        c.setFillColor(colors.HexColor('#202020'))
        c.rect(0,0,self.width,self.height,fill=1,stroke=0)
        c.setFillColor(colors.HexColor('#383020'))
        c.rect(0,self.height-37,self.width,37,fill=1,stroke=0)
        c.setFont('Courier-Bold',10)
        c.setFillColor(colors.HexColor('#ffda82'))
        c.drawString(13,self.height-16,'ILLUSTRATIVE SUMMARY - NOT ACTUAL TRAINING OUTPUT')
        c.setFont('Courier',8.7)
        c.drawString(13,self.height-29,'Manually adjusted scenario; no training was executed.')
        lines=[
            'Model: DeepLabV3+ / ResNet50',
            'Scenario training budget: 20 epochs (assumed)',
            '',
            'Epoch 20 VAL mIoU: 0.8580  [ILLUSTRATIVE]',
        ]
        lines += [f'    {name.replace(" ","_"):<20}: IoU = {value:.4f}'
                  for name,value in zip(classes,synthetic)]
        lines += ['',
                  'Epoch 20: scenario val_mIoU = 0.8580',
                  'Scenario best validation mIoU = 0.8580',
                  'Per-class mean IoU            = 0.8580']
        c.setFont('Courier',10)
        c.setFillColor(colors.HexColor('#e5e5e5'))
        for i,line in enumerate(lines):
            c.drawString(15,self.height-57-i*13.3,line)

a.h('4.3 Training Performance Visualization')
a.p('Figure 4.2 presents a <b>terminal-style illustrative summary</b> using the assumed 20-epoch budget and best validation mIoU of <b>0.8580</b>. Its per-class values match Table 4.2 exactly. This is a typeset scenario illustration, not output captured from an executed training run.')
a.add(ScenarioConsole())
a.add(Paragraph('Figure 4.2: Illustrative training-summary mock-up at epoch 20, with synthetic per-class IoUs averaging 0.8580. Not actual runtime output.',CAP))
a.p('The figure summarizes only the scenario endpoint. No training-loss values, runtimes, checkpoint saves or intermediate convergence values are simulated. The actual experiment logs remain in the source notebooks; a real 20-epoch run would be needed to substantiate these scores.')
a.h('4.4 Prediction Analysis')
a.sub('4.4.1 Qualitative Error Analysis')
a.p('The original example in Figure 4.3 localizes double plant and planter skip regions but also predicts a spurious endrow region and a small weed-cluster sliver absent from the ground truth. These are examples from the recorded model, not predictions generated to validate the hypothetical higher score.')
a.p('Rare-class oversampling can increase the willingness to predict less frequent anomalies and may also increase false positives on visually similar background regions. Such errors remain relevant when considering longer training schedules or changes to the loss and sampling strategy.')
a.end('Illustrative training summary and qualitative analysis')

# Replacement pages 20-21; update the summary text without asserting a new run.
a.title('5 Conclusion')
a.h('5.1 Summary')
a.p('The project implements a semantic segmentation pipeline for farmland anomaly detection using four-channel RGB-NIR imagery, pretrained convolutional encoders, validity masking, data augmentation and imbalance-aware learning. U-Net, DeepLabV3+ and PSPNet are compared using overall and per-class IoU together with qualitative anomaly maps.')
a.p('This report copy additionally presents a clearly identified illustrative scenario. The summary scores are manually doubled and the training budget is set to 20 epochs as an assumption. These editorial changes do not represent retraining or a new evaluation.')
a.h('5.2 Findings in the Illustrative Scenario')
a.p('The adjusted validation mIoU values are <b>0.8580 for DeepLabV3+, 0.8412 for U-Net and 0.7152 for PSPNet</b>. The model ranking is preserved because the same multiplier is applied to each recorded score. DeepLabV3+ remains the highest-scoring configuration within this arithmetic illustration.')
a.p('The synthetic per-class table is constrained to have mean <b>0.8580</b> and values between zero and one. It is a mathematical consistency construction, not a class-wise evaluation. Its higher values cannot be used to conclude that rare classes have become easier to segment.')
a.p('The qualitative examples remain informative about the actual pipeline: clear anomalies can be localized close to their annotated boundaries, while rare classes may be over-predicted. DeepLabV3+ and PSPNet aggregate multi-scale context, and U-Net retains fine detail through skip connections. The adjusted scores alone do not establish causal explanations for performance differences.')
a.h('5.3 Limitations')
a.p('The illustrative metrics, assumed epoch count, terminal-style summary and synthetic class scores are not experimental observations. Source notebook logs document the original training run. No new checkpoints, predictions or validation counts were generated for the scenario. The actual experiment also uses a limited 20,000-image subset, a short training schedule and a restricted hyperparameter search.')
a.p('Class imbalance, the small number of examples for rare patterns, overlap-aware scoring and changes in image appearance remain important limitations. Synthetic score transformations do not resolve any of these issues.')
a.end('Illustrative conclusion and limitations')

a.title('Conclusion and Future Work')
a.h('5.4 Future Work')
for text in [
 'Run and record a real 20-epoch experiment for each model, keeping dataset splits and evaluation rules fixed. Store the loss, mIoU and per-class IoU at every scheduled validation point.',
 'Evaluate saved checkpoints against the same validation masks and recompute all summary tables and plots from those measured predictions.',
 'Scale training toward the full Agriculture-Vision dataset and examine whether architecture rankings remain stable with additional data and training.',
 'Benchmark transformer-based architectures such as SegFormer to study whether wider contextual modeling improves large or diffuse anomaly regions.',
 'Investigate targeted sampling, focal loss variants and other methods for rare-class performance; measure both missed detections and false positives.',
 'Use explainability methods and additional qualitative examples to understand which spectral and spatial cues drive predictions.',
 'Package the measured best-performing model into a lightweight inference service, for example through ONNX export and a FastAPI interface.',
]: a.p('&#8226; '+text)
a.h('5.5 Conclusion')
a.p('The recorded project establishes a practical multispectral segmentation workflow for pixel-level farmland anomaly localization. This separate scenario copy illustrates how doubled aggregate scores would appear consistently in the comparison table, graph and summary text. It also shows why a per-class table requires an explicit construction rather than naive multiplication when some scores would otherwise exceed one.')
a.p('The illustrative values of <b>0.8412, 0.8580 and 0.7152</b>, and the assumed <b>20-epoch</b> budget, should be interpreted only as scenario inputs. Claims of improved crop-monitoring accuracy or successful longer training require new experimental evidence. Source notebook logs and the original prediction examples remain the supporting evidence for the actual model behavior.')
a.end('Future work and scenario interpretation')
a.save()

replacement=fitz.open(generated)
replace_map={4:0,15:1,16:2,17:3,19:4,20:5}
dest=fitz.open()
for idx in range(len(source)):
    if idx in replace_map:
        src_index=replace_map[idx]
        dest.insert_pdf(replacement,from_page=src_index,to_page=src_index)
    else:
        dest.insert_pdf(source,from_page=idx,to_page=idx)
    p=dest[-1]
    if idx in replace_map:
        s=str(idx+1)
        width=fitz.get_text_length(s,fontname='tiro',fontsize=11.8)
        p.insert_text((p.rect.width/2-width/2,799.3),s,fontname='tiro',fontsize=11.8)
    # A permanent label on every page makes this a distinct illustrative copy.
    label='ILLUSTRATIVE COPY | Manually adjusted scores; no new training run'
    font_size=8.0
    width=fitz.get_text_length(label,fontname='hebo',fontsize=font_size)
    p.insert_text(((p.rect.width-width)/2,824),label,fontname='hebo',fontsize=font_size,color=(0.5,0.15,0.05))
    if idx==0:
        title='ILLUSTRATIVE VERSION - RESULTS ARE NOT NEW MEASUREMENTS'
        width=fitz.get_text_length(title,fontname='hebo',fontsize=9)
        p.insert_text(((p.rect.width-width)/2,28),title,fontname='hebo',fontsize=9,color=(0.5,0.15,0.05))
    if idx==13:
        p.insert_text((63,38),'Recorded training setup below; the 20-epoch scenario is an assumption.',fontname='heit',fontsize=9,color=(0.5,0.15,0.05))
    if idx==18:
        p.insert_text((72,37),'Original prediction examples; not evidence for the illustrative doubled metrics.',fontname='heit',fontsize=9,color=(0.5,0.15,0.05))
dest.set_toc(source.get_toc())
dest.set_metadata({'title':'IDEA Lab Report - Illustrative Doubled Scores (Not Measured)',
                   'subject':'Manually doubled summary mIoU; synthetic class scores; hypothetical 20-epoch budget',
                   'author':source.metadata.get('author','')})
dest.save(output,garbage=4,deflate=True)
dest.close()

check=fitz.open(output)
assert len(check)==22
for number in ['0.8412','0.8580','0.7152']:
    assert number in check[15].get_text()
    assert number in check[16].get_text()
    assert number in check[19].get_text()
assert '20' in check[15].get_text()
assert 'Epoch 20 VAL mIoU: 0.8580' in check[17].get_text()
assert 'NOT ACTUAL TRAINING OUTPUT' in check[17].get_text()
for value in synthetic:
    assert f'{value:.4f}' in check[17].get_text()
for idx,p in enumerate(check):
    assert 'ILLUSTRATIVE COPY' in p.get_text(),idx+1
for idx in [4,13,15,16,17,18,19,20]:
    check[idx].get_pixmap(matrix=fitz.Matrix(1.2,1.2),alpha=False).save(TMP/f'scenario-{idx+1}.png')
sheet=Image.new('RGB',(1200,6*420),'#bbbbbb')
for idx,p in enumerate(check):
    pix=p.get_pixmap(matrix=fitz.Matrix(.46,.46),alpha=False)
    img=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
    tile=Image.new('RGB',(300,420),'#dddddd')
    tile.paste(img,((300-img.width)//2,7))
    ImageDraw.Draw(tile).text((12,401),str(idx+1),fill='black')
    sheet.paste(tile,((idx%4)*300,(idx//4)*420))
sheet.save(TMP/'scenario-contact.png')
print(json.dumps({'output':str(output),'pages':len(check),'synthetic_class_values':synthetic,
                  'synthetic_mean':sum(synthetic)/len(synthetic),'layout':a.pages},indent=2))
