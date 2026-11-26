import { AlertCircle } from 'lucide-react'

/** Page-level error, shown above content. */
export function ErrorNotice({ title, message }: { title: string; message: string }) {
  return (
    <div className="alert" role="alert">
      <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-red" strokeWidth={1.75} aria-hidden />
      <div>
        <p className="font-semibold">{title}</p>
        <p className="mt-0.5 text-label-2">{message}</p>
      </div>
    </div>
  )
}
