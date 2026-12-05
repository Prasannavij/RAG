import { Check } from 'lucide-react'
import { cx } from '../utils/format.js'

const STEPS = ['Upload', 'Configure', 'Build index', 'Chat']

// Shows where the user is in the upload -> configure -> build -> chat flow.
export default function FlowSteps({ current }) {
  return (
    <ol className="wf-steps" aria-label="Progress">
      {STEPS.map((label, index) => (
        <li key={label} className={cx('wf-step', index < current && 'wf-step-done', index === current && 'wf-step-current')}>
          <span className="wf-step-dot">{index < current ? <Check size={12} /> : index + 1}</span>
          <span>{label}</span>
        </li>
      ))}
    </ol>
  )
}
