import { X } from 'lucide-react'
import { cx } from '../utils/format.js'

const toneClasses = {
  green: 'badge-green', mint: 'badge-green', success: 'badge-green',
  violet: 'badge-violet', blue: 'badge-blue', red: 'badge-red',
  failed: 'badge-red', orange: 'badge-orange', yellow: 'badge-yellow',
  pink: 'badge-pink', slate: 'badge-slate', pending: 'badge-yellow',
  processing: 'badge-blue', completed: 'badge-green',
}

export function Badge({ children, tone, className = '' }) {
  const resolvedTone = tone || String(children).toLowerCase()
  return <span className={cx('badge', toneClasses[resolvedTone] || 'badge-slate', className)}>{children}</span>
}

export function Button({ children, variant = 'primary', size = 'md', className = '', ...props }) {
  return (
    <button className={cx('button', `button-${variant}`, `button-${size}`, className)} {...props}>
      {children}
    </button>
  )
}

export function Card({ children, className = '', ...props }) {
  return <section className={cx('card', className)} {...props}>{children}</section>
}

export function PageHeading({ eyebrow, title, description, actions }) {
  return (
    <div className="page-heading">
      <div>
        {eyebrow && <div className="eyebrow">{eyebrow}</div>}
        <h1>{title}</h1>
        {description && <p>{description}</p>}
      </div>
      {actions && <div className="page-actions">{actions}</div>}
    </div>
  )
}

export function StatCard({ icon: Icon, label, value, change, changeTone = 'positive', hint, accent = 'violet' }) {
  return (
    <Card className="stat-card">
      <div className="stat-top">
        <span className={`icon-tile tile-${accent}`}><Icon size={18} /></span>
        {change && <span className={`stat-change ${changeTone}`}>{change}</span>}
      </div>
      <div className="stat-value">{value}</div>
      <div className="stat-label">{label}</div>
      {hint && <div className="stat-hint">{hint}</div>}
    </Card>
  )
}

export function SectionTitle({ title, subtitle, action }) {
  return (
    <div className="section-title">
      <div>
        <h2>{title}</h2>
        {subtitle && <p>{subtitle}</p>}
      </div>
      {action && <div>{action}</div>}
    </div>
  )
}

export function Field({ label, hint, className = '', children }) {
  return (
    <label className={cx('field', className)}>
      <span className="field-label">{label}</span>
      {children}
      {hint && <span className="field-hint">{hint}</span>}
    </label>
  )
}

export function TextInput({ className = '', ...props }) {
  return <input className={cx('input', className)} {...props} />
}

export function SelectInput({ children, className = '', ...props }) {
  return <select className={cx('input select-input', className)} {...props}>{children}</select>
}

export function Toggle({ checked, onChange, label, description }) {
  return (
    <div className="toggle-row">
      <div>
        <div className="toggle-label">{label}</div>
        {description && <div className="toggle-description">{description}</div>}
      </div>
      <button type="button" className={cx('toggle', checked && 'toggle-on')} role="switch" aria-checked={checked} aria-label={label} onClick={() => onChange(!checked)}>
        <span />
      </button>
    </div>
  )
}

export function ProgressBar({ value, color = 'violet' }) {
  return <div className="progress-track"><div className={`progress-fill fill-${color}`} style={{ width: `${Math.min(100, Math.max(0, value))}%` }} /></div>
}

export function EmptyState({ icon: Icon, title, description, action }) {
  return (
    <div className="empty-state">
      {Icon && <span className="empty-icon"><Icon size={22} /></span>}
      <strong>{title}</strong>
      {description && <p>{description}</p>}
      {action}
    </div>
  )
}

export function Modal({ title, description, onClose, children, size = 'normal' }) {
  return (
    <div className="modal-backdrop" role="presentation" onMouseDown={(event) => event.target === event.currentTarget && onClose()}>
      <div className={cx('modal', size === 'large' && 'modal-large')} role="dialog" aria-modal="true" aria-labelledby="modal-title">
        <div className="modal-header">
          <div><h2 id="modal-title">{title}</h2>{description && <p>{description}</p>}</div>
          <button type="button" className="icon-button" aria-label="Close dialog" onClick={onClose}><X size={18} /></button>
        </div>
        {children}
      </div>
    </div>
  )
}

export function Toast({ message, type = 'success', onClose }) {
  return (
    <div className={`toast toast-${type}`} role="status">
      <span>{message}</span>
      <button type="button" className="icon-button" aria-label="Dismiss notification" onClick={onClose}><X size={16} /></button>
    </div>
  )
}
