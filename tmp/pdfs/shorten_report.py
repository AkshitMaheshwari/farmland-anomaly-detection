from pathlib import Path
from xml.sax.saxutils import escape
import json
import re
import pymupdf as fitz
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph, Table, TableStyle, Spacer

ROOT = Path(__file__).resolve().parents[2]
TMP = ROOT / 'tmp/pdfs'
OUT = ROOT / 'output/pdf/Idea_Lab_Report_Condensed_22_Pages.pdf'
W, H = 595.2756, 841.8898
LEFT, RIGHT, TOP, BOTTOM = 63, 63, 61, 64
WIDTH = W - LEFT - RIGHT
BODY = ParagraphStyle('body', fontName='Times-Roman', fontSize=11.5,
                      leading=15.2, alignment=TA_JUSTIFY, spaceAfter=8)
H1 = ParagraphStyle('h1', parent=BODY, fontName='Times-Bold', fontSize=21,
                    leading=25, spaceAfter=17, alignment=0)
H2 = ParagraphStyle('h2', parent=BODY, fontName='Times-Bold', fontSize=13,
                    leading=16, spaceBefore=8, spaceAfter=7, alignment=0)
H3 = ParagraphStyle('h3', parent=BODY, fontName='Times-Bold', fontSize=11.6,
                    leading=14, spaceBefore=4, spaceAfter=5, alignment=0)
SMALL = ParagraphStyle('small', parent=BODY, fontSize=10.1, leading=12.7,
                       alignment=0, spaceAfter=5)
CAP = ParagraphStyle('cap', parent=SMALL, alignment=TA_CENTER, spaceAfter=11)
EQ = ParagraphStyle('equation', parent=BODY, alignment=TA_CENTER,
                    fontSize=11.3, leading=17, spaceBefore=4, spaceAfter=10)

class PageWriter:
    def __init__(self, target):
        self.c = canvas.Canvas(str(target), pagesize=(W, H))
        self.pages = []
        self.y = H - TOP
    def add(self, item):
        if isinstance(item, str):
            item = Paragraph(item, BODY)
        self.y -= item.getSpaceBefore()
        _, height = item.wrap(WIDTH, self.y - BOTTOM)
        if self.y - height < BOTTOM:
            raise RuntimeError(f'Page {len(self.pages)+1} overflow by {BOTTOM-(self.y-height):.1f} points')
        item.drawOn(self.c, LEFT, self.y - height)
        self.y -= height + item.getSpaceAfter()
    def p(self, text): self.add(Paragraph(text, BODY))
    def h(self, text): self.add(Paragraph(text, H2))
    def sub(self, text): self.add(Paragraph(text, H3))
    def eq(self, text): self.add(Paragraph(text, EQ))
    def title(self, text): self.add(Paragraph(text, H1))
    def table(self, rows, widths, header=True, font=10.5, padding=6):
        style = ParagraphStyle('cell', parent=SMALL, fontSize=font, leading=font+3)
        cells = [[Paragraph(str(t), style) for t in row] for row in rows]
        t = Table(cells, colWidths=widths, hAlign='LEFT')
        commands = [('VALIGN',(0,0),(-1,-1),'TOP'),
                    ('TOPPADDING',(0,0),(-1,-1),padding),
                    ('BOTTOMPADDING',(0,0),(-1,-1),padding),
                    ('LINEBELOW',(0,-1),(-1,-1),0.5,colors.black)]
        if header:
            commands += [('BACKGROUND',(0,0),(-1,0),colors.HexColor('#ededed')),
                         ('LINEBELOW',(0,0),(-1,0),0.6,colors.black)]
        t.setStyle(TableStyle(commands))
        self.add(t)
        self.add(Spacer(1,9))
    def end(self, label):
        self.pages.append({'title':label, 'bottom':round(self.y,1)})
        self.c.showPage()
        self.y = H - TOP
    def save(self): self.c.save()

generated = TMP / 'condensed_sections.pdf'
a = PageWriter(generated)

# Final page 6: replace four pages of contents and lists with one page.
a.title('Contents')
a.table([
 ['Section', 'Page'],
 ['Certificate', '2'], ['Declaration', '3'], ['Acknowledgement', '4'], ['Abstract', '5'],
 ['<b>1 Introduction</b>', '7'], ['<b>2 Literature Survey</b>', '8'],
 ['2.1-2.4 Remote sensing, dataset and architectures', '8'],
 ['2.5-2.8 Loss functions, tools and related work', '9'],
 ['<b>3 Research Methodology</b>', '10'],
 ['3.1-3.2 Overall pipeline and dataset preparation', '10'],
 ['3.3-3.4 Preprocessing and augmentation', '11'],
 ['3.5-3.6 Class imbalance and model architecture', '12'],
 ['3.7-3.8 Forward propagation and loss function', '13'],
 ['3.9-3.10 Training strategy and hyperparameters', '14'],
 ['3.11-3.13 Evaluation, inference and algorithm', '15'],
 ['<b>4 Results</b>', '16'],
 ['4.1 Performance comparison', '16'],
 ['4.2 Per-class performance', '17'],
 ['4.3 Training performance visualization', '18'],
 ['4.4 Prediction analysis', '18-19'],
 ['<b>5 Conclusion</b>', '20-21'], ['<b>Bibliography</b>', '22'],
], [WIDTH-55,55], font=10.4)
a.end('Contents')

# Final page 7.
a.title('1 Introduction')
a.h('1.1 Deep Learning and Precision Agriculture')
a.p('Large farms require timely monitoring of crop health, water stress and planting defects. Manual field inspection is slow and cannot consistently cover extensive growing areas. Aerial imagery provides spatial coverage, while deep learning can identify patterns that are difficult to distinguish using simple colour thresholds or visual inspection alone.')
a.p('Semantic segmentation assigns a category to each image pixel, producing a map of anomaly location and extent. This is more informative for field management than a single image-level label. Combining visible RGB channels with Near-Infrared (NIR) imagery adds information about vegetation reflectance and supports the detection of stress patterns with weak visible signatures.')
a.h('1.2 Problem Statement')
a.p('This project investigates whether pretrained segmentation networks can localize multiple farmland anomalies from RGB-NIR aerial tiles while accounting for severe class imbalance, overlapping annotations and variation in anomaly size. Agriculture-Vision (2021) supplies paired imagery and pixel-level masks for nine anomaly categories, together with farmland boundary and sensor-validity masks [1].')
a.p('The principal difficulties are the dominance of common classes, the small number of examples for rare patterns, illumination changes and non-exclusive labels. A practical pipeline must preserve spectral alignment, exclude invalid pixels and evaluate predictions using the dataset\'s overlap-aware scoring rule.')
a.h('1.3 Objectives and Contributions')
for text in [
 'Fuse RGB and NIR imagery into four-channel tensors and construct validity-aware segmentation targets.',
 'Build reproducible data loading, augmentation and rare-class-aware sampling for a fixed training subset.',
 'Compare U-Net with EfficientNet-B3, DeepLabV3+ with ResNet-50 and PSPNet with ResNet-50 under a shared processing and evaluation pipeline.',
 'Train with a combined masked cross-entropy and Dice objective, and evaluate overall mIoU, per-class IoU and qualitative predictions.',
]: a.p('&#8226; ' + text)
a.h('1.4 Report Organization')
a.p('Chapter 2 reviews the relevant literature. Chapter 3 describes the data, models, training and evaluation workflow. Chapter 4 presents the experimental results and prediction examples. Chapter 5 discusses the findings, limitations and future work.')
a.end('Introduction')

# Final pages 8-9.
a.title('2 Literature Survey')
a.h('2.1 Conventional Farm Monitoring')
a.p('Remote sensing and UAV imagery extend the coverage of manual crop scouting. Index-based approaches, including vegetation indices derived from visible and NIR bands, summarize spectral differences associated with vegetation health. Their usefulness depends on crop type, illumination and field conditions; a single threshold does not capture the diverse appearance of weeds, water, planting defects and storm damage.')
a.p('The survey by Kamilaris and Prenafeta-Boldu [9] describes the adoption of deep learning across crop classification, disease detection, weed recognition and yield estimation. These methods learn spatial and spectral representations from data, reducing dependence on manually selected image features.')
a.h('2.2 Agricultural Semantic Segmentation')
a.p('Agriculture-Vision [1] provides a large benchmark for aerial agricultural pattern analysis. Its RGB and NIR imagery supports multispectral learning, while pixel-level anomaly masks make it suitable for dense localization. Class imbalance and overlapping labels require explicit treatment during both training and scoring.')
a.p('Transfer learning adapts encoders pretrained on general image collections to agricultural imagery. This project follows that approach with four-channel input and compares three convolutional segmentation architectures. SegFormer [10], which uses transformer-based representations, was considered during planning and remains a future extension.')
a.h('2.3 Encoder Backbones')
a.p('ResNet [5] uses residual connections to train deep feature extractors. EfficientNet [6] balances network depth, width and input resolution through compound scaling. Here, EfficientNet-B3 is paired with U-Net, and ResNet-50 is paired with DeepLabV3+ and PSPNet. Because encoder and decoder choices both differ across these configurations, the comparison concerns the complete model configurations.')
a.h('2.4 Model Architectures')
a.sub('2.4.1 U-Net')
a.p('U-Net [2] combines an encoder-decoder structure with skip connections that retain fine spatial information. These connections are useful for narrow or irregular patterns such as waterways and planter skips. U-Net with an EfficientNet-B3 encoder serves as the baseline configuration.')
a.sub('2.4.2 PSPNet and 2.4.3 DeepLabV3+')
a.p('PSPNet [3] aggregates local and global context through pooling at several spatial scales. DeepLabV3+ [4] combines atrous spatial pyramid pooling with a decoder that refines boundaries. Both approaches address variation in anomaly extent; their ResNet-50 encoders are adapted to accept RGB-NIR input.')
a.end('Literature: background and architectures')

a.title('Literature Survey')
a.h('2.5 Losses for Class-Imbalanced Segmentation')
a.p('Pixel-wise cross-entropy can be dominated by frequent categories. Dice loss, associated with V-Net [7], instead measures region overlap and gives small foreground classes a more direct training signal. Focal loss [8] reduces the contribution of easy predictions and provides another approach to imbalanced learning. This study uses equally weighted masked cross-entropy and Dice losses, supported by weighted patch sampling and rare-class representation in validation.')
a.h('2.6 Tools and Frameworks')
a.p('PyTorch [12] supplies model training, automatic differentiation and mixed precision. Segmentation Models PyTorch [13] supplies the encoder-decoder implementations and pretrained backbones. Albumentations [11] synchronizes geometric transforms across images and masks. Hugging Face Hub provides access to the dataset archive.')
a.h('2.7 Comparative Summary of Related Work')
a.table([
 ['Work', 'Contribution and relevance', 'Limitation / adaptation'],
 ['Agriculture-Vision [1]', 'RGB-NIR aerial benchmark with pixel-level agricultural patterns.', 'Long-tailed classes and overlapping labels complicate learning and evaluation.'],
 ['U-Net [2]', 'Skip-connected decoder preserves spatial detail.', 'Originally developed for biomedical images; needs multispectral input adaptation.'],
 ['PSPNet [3]', 'Pyramid pooling combines context at multiple scales.', 'Additional computation; agricultural performance must be evaluated empirically.'],
 ['DeepLabV3+ [4]', 'Atrous context aggregation with boundary refinement.', 'Requires compatible encoder features and four-channel adaptation.'],
 ['V-Net / Dice loss [7]', 'Optimizes overlap for small foreground structures.', 'Requires a masked multiclass formulation for this task.'],
 ['Agricultural DL survey [9]', 'Reviews learned methods across agricultural applications.', 'Predates newer large-scale agricultural segmentation benchmarks.'],
], [95,195,WIDTH-290], font=10.1)
a.add(Paragraph('Table 2.1: Related work relevant to multispectral farmland segmentation.', CAP))
a.h('2.8 Summary')
a.p('The literature motivates multispectral input, direct comparison of complementary segmentation architectures and explicit treatment of imbalance. The resulting experiment combines RGB-NIR fusion, pretrained encoders, masked overlap-aware training and evaluation, and qualitative inspection of the predicted anomaly maps.')
a.end('Literature: losses, tools and related work')

# Final pages 10-15: retain all major methodology sections in six pages.
a.title('3 Research Methodology')
a.h('3.1 Overall Pipeline')
a.p('Farmland anomaly detection is formulated as ten-class semantic segmentation: nine anomaly categories and background. A shared pipeline prepares the data, adapts pretrained models, trains with validity-masked losses and scores the resulting dense predictions. This keeps preprocessing, supervision and evaluation consistent across model configurations.')
a.table([
 ['1. Dataset acquisition', '2. RGB-NIR fusion', '3. Augmentation'],
 ['Extract train/validation data; select reproducible subset.', 'Stack four channels; construct labels and validity masks.', 'Apply synchronized image and mask transforms.'],
 ['4. Imbalance handling', '5. Model training', '6. Evaluation / inference'],
 ['Weighted sampling and rare-class-aware validation split.', 'U-Net / DeepLabV3+ / PSPNet; Dice + cross-entropy.', 'Overlap-aware mIoU and dense anomaly maps.'],
], [WIDTH/3]*3, font=10.4)
a.add(Paragraph('Figure 3.1: Overall methodology, from dataset preparation to anomaly-map evaluation.', CAP))
a.h('3.2 Dataset Preparation')
a.p('The Agriculture-Vision (2021) data are obtained through the shi-labs/Agriculture-Vision repository on Hugging Face. Each 512 x 512 tile contains paired RGB and NIR imagery, a farmland boundary map, a sensor-validity mask and independent binary masks for the anomaly classes. Several class masks may be active at the same pixel.')
a.table([
 ['Label group', 'Classes'],
 ['Normal farmland', 'Background'],
 ['Agricultural anomalies', 'Double plant, drydown, endrow, nutrient deficiency, planter skip, storm damage, water, waterway and weed cluster'],
], [125,WIDTH-125], font=11)
a.p('Only the training and validation partitions are extracted. A deterministic shuffle with seed 42 selects a 20,000-image subset from the training pool, constraining computation while making the experiment reproducible. The same subset construction is used for the compared model configurations.')
a.p('The sampled anomaly distribution is strongly imbalanced: drydown, nutrient deficiency and weed cluster jointly account for approximately 85% of annotated anomaly pixels, while storm damage and planter skip together occupy less than 2%. Section 3.5 describes how sampling and validation allocation address this imbalance.')
a.end('Methodology: pipeline and data')

a.title('Data Preparation')
a.h('3.3 Data Preprocessing')
a.sub('3.3.1 Multispectral Fusion')
a.p('A custom dataset loader reads co-registered RGB and single-channel NIR images and concatenates them along the channel dimension. The input therefore retains visible texture and near-infrared reflectance at each pixel.')
a.eq('I = concatenate(I<sub>RGB</sub>, I<sub>NIR</sub>), &nbsp; shape(I) = H x W x 4. &nbsp; (3.1)')
a.sub('3.3.2 Validity Masking')
a.p('The farmland boundary mask B and sensor-validity mask S are combined using logical AND. Pixels outside farmland or affected by invalid sensor readings are excluded from loss computation and evaluation.')
a.eq('V(u,v) = B(u,v) AND S(u,v), &nbsp; V(u,v) in {0,1}. &nbsp; (3.2)')
a.sub('3.3.3 Target Construction under Label Overlap')
a.p('Training uses one categorical target per pixel. Starting from background, binary class masks are applied in a fixed order from common to rare categories; a later active mask overwrites an earlier assignment. This retains the higher-priority rare label at an overlap. The independent ground-truth masks remain relevant to overlap-aware validation.')
a.sub('3.3.4 Tensor Conversion and Normalization')
a.p('The fused image is transposed to channel-height-width ordering and divided by 255, producing a four-channel floating-point tensor in [0,1]. The target label map is integer-valued and the validity mask is converted to a floating-point tensor.')
a.h('3.4 Data Augmentation')
a.p('Albumentations applies spatial transforms synchronously to the image, label map and validity mask. This preserves pixel alignment while exposing the model to variation in geometry and appearance. Validation and inference use deterministic preprocessing.')
a.table([
 ['Transform', 'Configuration'],
 ['Random crop', '320 x 320 from a 512 x 512 tile'],
 ['Flips and rotation', 'Horizontal / vertical flips; random 90-degree rotation'],
 ['Shift / scale / rotation', 'Limits: 0.05 / 0.1 / 15 degrees'],
 ['Brightness / contrast', 'Limit 0.15 each'],
 ['Gaussian noise', 'Variance sampled from [5,20]'],
], [150,WIDTH-150], font=10.6)
a.end('Methodology: preprocessing and augmentation')

a.title('Sampling and Model Design')
a.h('3.5 Class Imbalance Handling')
a.sub('3.5.1 Weighted Sampling')
a.p('Each training image receives a weight based on the anomaly classes it contains. A WeightedRandomSampler draws tiles with replacement, increasing the exposure of infrequent patterns. Representative class weights in the report are 5.0 for storm damage, 4.5 for planter skip and 3.0 for endrow, waterway, double plant and water; dominant classes use near-unity weights.')
a.eq('P(sample i) = w<sub>i</sub> / sum<sub>j=1..N</sub> w<sub>j</sub>. &nbsp; (3.5)')
a.sub('3.5.2 Stratified Validation Split')
a.p('Examples containing rare classes are allocated to validation before randomly splitting the remaining data. This reduces the risk that a rare category is entirely absent from validation. It supports per-class scoring, although uncertainty can remain high when only a small number of examples is available.')
a.h('3.6 Model Architecture')
a.sub('3.6.1 Four-Channel Input Adaptation')
a.p('The first convolution of each ImageNet-pretrained encoder is expanded from three to four input channels. The RGB filter weights are copied and the NIR filter is initialized as their channel-wise mean. The remaining pretrained representation is retained for fine-tuning.')
a.eq("W'<sub>RGB</sub> = W<sub>RGB</sub>, &nbsp; W'<sub>NIR</sub> = (W<sub>R</sub> + W<sub>G</sub> + W<sub>B</sub>)/3. &nbsp; (3.6)")
a.table([
 ['Configuration', 'Feature aggregation and decoder'],
 ['3.6.2 U-Net<br/>EfficientNet-B3', 'Multi-resolution skip connections carry spatial detail from encoder to decoder. This is the baseline configuration.'],
 ['3.6.3 DeepLabV3+<br/>ResNet-50', 'ASPP combines dilated convolutions and global context; a lightweight decoder refines boundaries.'],
 ['3.6.4 PSPNet<br/>ResNet-50', 'Pyramid pooling at multiple grid resolutions aggregates local and scene-level context before upsampling.'],
], [155,WIDTH-155], font=10.7)
a.p('DeepLabV3+ uses parallel atrous branches, described with dilation rates {1,6,12,18}, plus global average pooling. An initial EfficientNet-B3 pairing caused incompatible feature-map dimensions in the decoder path, so ResNet-50 was used. PSPNet pools at grids such as 1 x 1, 2 x 2, 3 x 3 and 6 x 6. SegFormer was considered but not included in the completed comparison.')
a.end('Methodology: sampling and architectures')

a.title('Forward Pass and Loss')
a.h('3.7 Feature Extraction and Forward Propagation')
a.p('For a normalized input tensor with shape 4 x H x W, the encoder produces a hierarchy of feature maps at progressively coarser scales. The decoder combines these features, using skip connections where applicable, and returns a ten-channel dense logit map. Channel-wise softmax converts logits into per-pixel class probabilities.')
a.eq('Z = f<sub>theta</sub>(I), &nbsp; shape(Z) = K x H x W, &nbsp; K = 10. &nbsp; (3.8)')
a.eq('P<sub>k</sub>(u,v) = exp(Z<sub>k</sub>(u,v)) / sum<sub>c=1..K</sub> exp(Z<sub>c</sub>(u,v)). &nbsp; (3.9)')
a.p('Each valid pixel is supervised with the priority-resolved target label. The target and validity mask must undergo the same geometric transformations as the image; otherwise the network would receive spatially inconsistent supervision.')
a.h('3.8 Loss Function')
a.p('The training objective combines pixel classification and region overlap. Both components exclude invalid pixels through V. Their equal weighting balances local classification errors with the size and coverage of predicted class regions.')
a.sub('3.8.1 Masked Cross-Entropy')
a.eq('L<sub>CE</sub> = sum<sub>u,v</sub> [V(u,v) x (-log P<sub>Y(u,v)</sub>(u,v))]<br/>/ (sum<sub>u,v</sub> V(u,v) + epsilon). &nbsp; (3.10)')
a.p('The loss is first computed independently at every pixel, multiplied by the validity mask and normalized by the number of valid pixels. The constant epsilon = 10<super>-6</super> avoids division by zero when no valid pixels are present.')
a.sub('3.8.2 Masked Dice Loss')
a.p('Let p<sub>k</sub> and y<sub>k</sub> denote the softmax probability and one-hot target for class k. Sums below are restricted to valid pixels. The class Dice score compares their intersection with their combined mass.')
a.eq('D<sub>k</sub> = (2 sum<sub>valid</sub> p<sub>k</sub>y<sub>k</sub> + delta)<br/>/ (sum<sub>valid</sub> p<sub>k</sub> + sum<sub>valid</sub> y<sub>k</sub> + delta).<br/>L<sub>Dice</sub> = 1 - (1/K) sum<sub>k=1..K</sub> D<sub>k</sub>, &nbsp; delta = 1. &nbsp; (3.11)')
a.p('Laplace smoothing handles classes absent from a batch. Averaging overlap across classes reduces the dominance of large regions compared with an objective based only on independent pixel counts.')
a.sub('3.8.3 Combined Objective')
a.eq('L = 0.5 L<sub>CE</sub> + 0.5 L<sub>Dice</sub>. &nbsp; (3.12)')
a.end('Methodology: forward pass and losses')

a.title('Training Configuration')
a.h('3.9 Training Strategy and Optimization')
a.sub('3.9.1 Optimizer and Learning-Rate Schedule')
a.p('AdamW updates the network parameters using adaptive gradient moments and decoupled weight decay. The initial learning rate is 10<super>-4</super> and weight decay is 10<super>-5</super>. Cosine annealing reduces the learning rate over the training schedule, allowing larger early updates and finer updates later.')
a.eq('eta<sub>t</sub> = eta<sub>min</sub> + 0.5(eta<sub>max</sub> - eta<sub>min</sub>)<br/>x [1 + cos(pi t/T)]. &nbsp; (3.14)')
a.sub('3.9.2 Mixed-Precision Training')
a.p('Automatic mixed precision reduces GPU memory use and accelerates supported operations. Dynamic gradient scaling protects small reduced-precision gradients from underflow. The scaler coordinates backpropagation and the optimizer step, updating the scale as training proceeds.')
a.sub('3.9.3 Checkpointing')
a.p('Validation is performed every second epoch to limit evaluation cost. The checkpoint with the highest observed validation mIoU is saved for inference. The selected checkpoint need not be the final one: the reported PSPNet maximum occurs at epoch 10, whereas the U-Net and DeepLabV3+ maxima occur at epoch 12.')
a.h('3.10 Hyperparameter Configuration')
a.table([
 ['Hyperparameter', 'Configuration'],
 ['Optimizer', 'AdamW'], ['Initial learning rate', '1 x 10<super>-4</super>'],
 ['Weight decay', '1 x 10<super>-5</super>'], ['Learning-rate schedule', 'Cosine annealing'],
 ['Loss', '0.5 masked cross-entropy + 0.5 masked Dice'],
 ['Training crop', '320 x 320 pixels'], ['Input', '4 channels: RGB + NIR'],
 ['Output categories', '10: background and nine anomaly classes'],
 ['Training subset', '20,000 images; random seed 42'],
 ['Precision', 'Mixed FP16 / FP32 with gradient scaling'],
 ['Validation frequency', 'Every 2 epochs'],
 ['Checkpoint criterion', 'Highest observed validation mIoU'],
], [178,WIDTH-178], font=10.5, padding=4.5)
a.add(Paragraph('Table 3.1: Training hyperparameter configuration.', CAP))
a.end('Methodology: optimization and hyperparameters')

a.title('Evaluation and Inference')
a.h('3.11 Validation Strategy and Evaluation Metric')
a.p('Ground-truth masks can assign several anomaly labels to one pixel. Under the overlap-aware rule, a predicted class is accepted when it belongs to that pixel\'s ground-truth label set. Otherwise it contributes a false positive for the prediction and false negatives for the active ground-truth classes. Counts are accumulated over valid validation pixels.')
a.eq('IoU<sub>c</sub> = TP<sub>c</sub> / (TP<sub>c</sub> + FP<sub>c</sub> + FN<sub>c</sub>). &nbsp; (3.15)<br/>mIoU = (1/|K\'|) sum<sub>c in K\'</sub> IoU<sub>c</sub>. &nbsp; (3.16)')
a.p('K\' contains the classes with defined IoU; undefined entries are excluded from the mean. Per-class scores are retained alongside mIoU so that weak categories are visible. Training and validation loss provide complementary indicators of optimization behaviour.')
a.h('3.12 Inference and Anomaly Map Generation')
a.p('Inference repeats RGB-NIR fusion, normalization and tensor conversion without random augmentation. The saved network produces class probabilities and the highest-probability class is selected at each pixel. Predictions are restricted to valid farmland pixels and exported for quantitative evaluation or visualization.')
a.eq('Predicted label(u,v) = arg max<sub>k</sub> P<sub>k</sub>(u,v). &nbsp; (3.17)')
a.h('3.13 Algorithm Workflow')
steps = [
 'Prepare the fixed subset, rare-class-aware split and weighted training sampler.',
 'Initialize a pretrained encoder-decoder and adapt its input convolution to four channels.',
 'Initialize AdamW, cosine annealing and the mixed-precision gradient scaler; set best mIoU to zero.',
 'For each epoch, load a sampled mini-batch, fuse channels and apply synchronized image-mask augmentation.',
 'Compute logits, masked cross-entropy and masked Dice; backpropagate the combined loss and update the parameters with gradient scaling.',
 'Update the learning-rate schedule after the epoch.',
 'Every two epochs and at the final epoch, predict validation tiles and accumulate overlap-aware class counts.',
 'Compute per-class IoU and mIoU; save the checkpoint if mIoU improves.',
 'Return the best checkpoint and generate dense anomaly maps for inspection.',
]
for i,text in enumerate(steps,1):
    a.add(Paragraph(f'<b>{i}.</b> {text}', SMALL))
a.add(Paragraph('Algorithm 1: Shared training, checkpoint selection and inference workflow.', CAP))
a.end('Methodology: evaluation and algorithm')

# Final page 22: consolidate the duplicated bibliography into 13 unique entries.
a.title('Bibliography')
refs = [
 'M. T. Chiu et al., "Agriculture-Vision: A Large Aerial Image Database for Agricultural Pattern Analysis," Proc. IEEE/CVF CVPR, 2020.',
 'O. Ronneberger, P. Fischer and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," Proc. MICCAI, 2015, pp. 234-241.',
 'H. Zhao, J. Shi, X. Qi, X. Wang and J. Jia, "Pyramid Scene Parsing Network," Proc. IEEE CVPR, 2017, pp. 2881-2890.',
 'L.-C. Chen, Y. Zhu, G. Papandreou, F. Schroff and H. Adam, "Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation," Proc. ECCV, 2018, pp. 801-818.',
 'K. He, X. Zhang, S. Ren and J. Sun, "Deep Residual Learning for Image Recognition," Proc. IEEE CVPR, 2016, pp. 770-778.',
 'M. Tan and Q. Le, "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks," Proc. ICML, 2019, pp. 6105-6114.',
 'F. Milletari, N. Navab and S.-A. Ahmadi, "V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation," Proc. 3DV, 2016, pp. 565-571.',
 'T.-Y. Lin, P. Goyal, R. Girshick, K. He and P. Dollar, "Focal Loss for Dense Object Detection," Proc. IEEE ICCV, 2017, pp. 2999-3007.',
 'A. Kamilaris and F. X. Prenafeta-Boldu, "Deep Learning in Agriculture: A Survey," Computers and Electronics in Agriculture, vol. 147, pp. 70-90, 2018.',
 'E. Xie et al., "SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers," Advances in Neural Information Processing Systems, vol. 34, pp. 12077-12090, 2021.',
 'A. Buslaev et al., "Albumentations: Fast and Flexible Image Augmentations," Information, vol. 11, no. 2, p. 125, 2020.',
 'A. Paszke et al., "PyTorch: An Imperative Style, High-Performance Deep Learning Library," Advances in Neural Information Processing Systems, vol. 32, 2019.',
 'P. Iakubovskii, "Segmentation Models PyTorch," GitHub repository, 2019. Available: https://github.com/qubvel/segmentation_models.pytorch',
]
for n,ref in enumerate(refs,1):
    a.add(Paragraph(f'[{n}] {escape(ref)}', ParagraphStyle('ref', parent=BODY, fontSize=10.8,leading=14,spaceAfter=10,alignment=0)))
a.end('Bibliography')
a.save()

src = fitz.open(ROOT / 'Idea Lab Report.pdf')
new = fitz.open(generated)
assert len(new) == 11
dest = fitz.open()
mapping = []
def original(i):
    dest.insert_pdf(src, from_page=i, to_page=i)
    mapping.append({'kind':'original','page':i+1})
def revised(i):
    dest.insert_pdf(new, from_page=i, to_page=i)
    mapping.append({'kind':'revised','section':a.pages[i]['title']})
for i in range(5): original(i)
for i in range(10): revised(i)
for i in range(26,32): original(i)
revised(10)
assert len(dest) == 22

# Replace only the page-number footer on retained pages.
for idx, page in enumerate(dest):
    if idx < 2:
        continue
    if mapping[idx]['kind'] == 'original':
        footer = fitz.Rect(W/2-24, 786, W/2+24, 807)
        page.add_redact_annot(footer, fill=(1,1,1))
        page.apply_redactions(images=0, graphics=0)
    number = str(idx+1)
    number_width = fitz.get_text_length(number, fontname='tiro', fontsize=11.8)
    page.insert_text((W/2-number_width/2,799.3), number,
                     fontname='tiro', fontsize=11.8)

toc = [
 [1,'Certificate',2], [1,'Declaration',3], [1,'Acknowledgement',4],
 [1,'Abstract',5], [1,'Contents',6], [1,'1 Introduction',7],
 [1,'2 Literature Survey',8], [1,'3 Research Methodology',10],
 [2,'3.1 Pipeline and dataset',10], [2,'3.3 Preprocessing and augmentation',11],
 [2,'3.5 Sampling and architectures',12], [2,'3.7 Forward pass and loss',13],
 [2,'3.9 Training configuration',14], [2,'3.11 Evaluation and inference',15],
 [1,'4 Results',16], [2,'4.1 Performance comparison',16],
 [2,'4.2 Per-class performance',17], [2,'4.3 Training visualization',18],
 [2,'4.4 Prediction analysis',18], [1,'5 Conclusion',20], [1,'Bibliography',22],
]
dest.set_toc(toc)
dest.set_metadata({'title':'Multi-Class Farmland Anomaly Detection Using RGB-NIR Aerial Imagery',
                   'subject':'Condensed IDEA Lab internship report; original experimental results retained',
                   'author':'Kawaljeet Singh; Akshit Maheshwari; Ansh Kumar Jha; Harsh Pachauri; Samarth Agrawal'})
dest.save(OUT, garbage=4, deflate=True)
dest.close()

# Verify every original Results page is identical above the footer.
check = fitz.open(OUT)
for idx in range(2,len(check)):
    footer_text = check[idx].get_text(clip=fitz.Rect(260,786,335,810)).strip()
    assert footer_text == str(idx+1), (idx+1, footer_text)
preserved = []
for final_idx, old_idx in zip(range(15,19),range(26,30)):
    clip = fitz.Rect(0,0,W,785)
    old = src[old_idx].get_pixmap(matrix=fitz.Matrix(1,1), clip=clip, alpha=False)
    got = check[final_idx].get_pixmap(matrix=fitz.Matrix(1,1), clip=clip, alpha=False)
    same = old.samples == got.samples
    if not same: raise RuntimeError(f'Results page {final_idx+1} changed')
    preserved.append(final_idx+1)

# Render a contact sheet for full-document review and full-size revised pages.
from PIL import Image, ImageOps, ImageDraw
thumbs = []
for idx,page in enumerate(check):
    pix = page.get_pixmap(matrix=fitz.Matrix(0.46,0.46), alpha=False)
    img = Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
    tile = Image.new('RGB',(300,420),'#dddddd')
    tile.paste(img,((300-img.width)//2,7))
    ImageDraw.Draw(tile).text((12,401),str(idx+1),fill='black')
    thumbs.append(tile)
sheet=Image.new('RGB',(300*4,420*6),'#bbbbbb')
for idx,tile in enumerate(thumbs): sheet.paste(tile,((idx%4)*300,(idx//4)*420))
sheet.save(TMP/'condensed-contact.png')
for idx in [5,6,7,8,9,10,11,12,13,14,16,17,18,21]:
    check[idx].get_pixmap(matrix=fitz.Matrix(1.25,1.25),alpha=False).save(TMP/f'condensed-{idx+1}.png')
report={'output':str(OUT),'page_count':len(check),'results_pixel_identical_pages':preserved,
        'generated_page_layout':a.pages,'page_mapping':mapping}
(TMP/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
