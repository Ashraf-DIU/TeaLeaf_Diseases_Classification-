export default function ResearchPage() {
  return (
    <article className="space-y-4">
      <h1 className="text-2xl font-bold text-tea-900">Research behind TeaGuard AI</h1>
      <section className="card space-y-2 text-sm text-slate-700">
        <h2 className="font-semibold text-tea-900">Question</h2>
        <p>Does explicitly modelling local lesion features, global leaf context and relations between leaf regions improve tea-leaf disease classification and generalisation compared with established CNN and Transformer approaches?</p>
      </section>
      <section className="card space-y-2 text-sm text-slate-700">
        <h2 className="font-semibold text-tea-900">Models compared</h2>
        <ul className="list-disc pl-5">
          <li>Customised CNNs trained from scratch</li>
          <li>Pretrained CNNs: ResNet50, DenseNet121, EfficientNet-B0, ConvNeXt-Tiny</li>
          <li>Vision Transformers: ViT-B/16, Swin-Tiny</li>
          <li>CNN + ViT hybrids and CNN + graph neural networks (GCN, GraphSAGE, GAT)</li>
          <li>Proposed <b>RAT-GFN</b>: CNN + ViT + graph attention network with gated feature fusion</li>
        </ul>
      </section>
      <section className="card space-y-2 text-sm text-slate-700">
        <h2 className="font-semibold text-tea-900">Evaluation</h2>
        <p>Leakage-aware train/validation/test splits, five-fold cross-validation, ablation studies, statistical tests, calibration, robustness tests and external validation on an independent dataset.</p>
        <p>The model shown on the Detect page is selected for deployment (accuracy, robustness, calibration and speed), which is not necessarily the highest-scoring research model. See the History page for the deployed model name.</p>
        <p className="text-slate-500">Add your paper title, DOI/preprint link and final metrics here once the manuscript is ready.</p>
      </section>
    </article>
  );
}
