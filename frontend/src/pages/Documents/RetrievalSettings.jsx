import { AlertTriangle } from 'lucide-react'
import { Field, TextInput, Toggle } from '../../components/ui.jsx'

// Query-time settings: used on the configure page and in the chat's Answer settings.
// onChange(key, value) is called for every change.
export default function RetrievalSettings({ value, onChange, limits = { top_k: [1, 20] }, rerankerModel = 'cross-encoder/ms-marco-MiniLM-L-6-v2', compact = false }) {
  const [minK, maxK] = limits.top_k
  const number = (key) => (event) => event.target.value !== '' && onChange(key, Number(event.target.value))
  const keep = value.rerank ? value.rerank_top_n : value.top_k
  const rerankTooMany = value.rerank && value.rerank_top_n > value.top_k

  return <div className={compact ? 'wf-retrieval wf-retrieval-compact' : 'wf-retrieval'}>
    <div className="wf-field-grid">
      <Field label="Top-k (chunks retrieved)" hint="How many of the closest chunks the vector search returns. With reranking on, these are the candidates the reranker chooses from.">
        <TextInput type="number" min={minK} max={maxK} value={value.top_k} onChange={number('top_k')} />
      </Field>
      <Field label={`Similarity threshold: ${Number(value.similarity_threshold).toFixed(2)}`} hint="Chunks with cosine similarity below this are dropped before answering. Higher is stricter. If nothing passes, the app says it could not find an answer instead of guessing. 0 turns it off.">
        <input className="wf-range" type="range" min="0" max="1" step="0.05" value={value.similarity_threshold} onChange={(event) => onChange('similarity_threshold', Number(event.target.value))} />
      </Field>
    </div>

    <Toggle checked={value.rerank} onChange={(checked) => onChange('rerank', checked)} label="Rerank retrieved chunks" description={`A cross-encoder (${rerankerModel}) reads the question and each chunk together and reorders them. More accurate than vector similarity alone, but slower. The model downloads once on first use.`} />

    <div className="wf-field-grid">
      <Field label="Keep after reranking (top-n)" hint="How many of the reranked chunks are sent to the LLM. Must not be more than top-k.">
        <TextInput type="number" min={minK} max={value.top_k} value={value.rerank_top_n} onChange={number('rerank_top_n')} disabled={!value.rerank} />
      </Field>
      <Field label={`Temperature: ${Number(value.temperature).toFixed(1)}`} hint="How creative the LLM is. Keep it low (0–0.3) for factual answers from a document.">
        <input className="wf-range" type="range" min="0" max="1.5" step="0.1" value={value.temperature} onChange={(event) => onChange('temperature', Number(event.target.value))} />
      </Field>
    </div>

    {rerankTooMany
      ? <p className="wf-note wf-warn"><AlertTriangle size={14} /> Keep after reranking ({value.rerank_top_n}) is more than top-k ({value.top_k}). Lower it or raise top-k.</p>
      : value.rerank && value.rerank_top_n === value.top_k
        ? <p className="wf-note wf-warn"><AlertTriangle size={14} /> Top-k equals keep after reranking ({value.top_k}), so reranking only reorders and never filters. Retrieve more candidates, for example top-k {Math.min(value.top_k * 2, maxK)}.
            <button type="button" className="text-link" onClick={() => onChange('top_k', Math.min(value.top_k * 2, maxK))}>Use top-k {Math.min(value.top_k * 2, maxK)}</button></p>
      : <p className="wf-note">Pipeline: retrieve {value.top_k} → drop below {Number(value.similarity_threshold).toFixed(2)} similarity → {value.rerank ? `rerank and keep ${keep}` : `keep up to ${keep}`} → send to the LLM.</p>}
  </div>
}
