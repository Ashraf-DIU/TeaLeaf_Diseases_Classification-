export default function AboutPage() {
  return (
    <article className="space-y-4">
      <h1 className="text-2xl font-bold text-tea-900">About</h1>
      <section className="card space-y-2 text-sm text-slate-700">
        <p>TeaGuard AI is an intelligent tea-leaf disease detection system built as a final-year design project and research prototype. It classifies a leaf photo into six categories and explains the decision with Grad-CAM.</p>
        <p><b>Classes:</b> Tea algal leaf spot, Helopeltis damage, Healthy, Gray blight, Caterpillar damage, Brown blight.</p>
      </section>
      <section className="card space-y-2 text-sm text-slate-700">
        <h2 className="font-semibold text-tea-900">Limitations</h2>
        <ul className="list-disc pl-5">
          <li>Trained on one image collection with simple backgrounds; field photos with clutter, shadows or several leaves may be classified less reliably.</li>
          <li>The model has no &quot;not a tea leaf&quot; class and will still output one of the six classes for unrelated images.</li>
          <li>It is a decision-support aid and not a replacement for an agronomist or laboratory diagnosis.</li>
          <li>Uploaded images are processed to produce the prediction; the history shown here is stored only in your browser.</li>
        </ul>
      </section>
    </article>
  );
}
