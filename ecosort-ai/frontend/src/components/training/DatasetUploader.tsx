import { useCallback, useRef, useState, type ChangeEvent, type DragEvent } from 'react'
import { FileImage, UploadCloud } from 'lucide-react'
import { WASTE_CLASSES } from '../../types/model'
import { titleCase } from '../../utils/format'

interface DatasetUploaderProps {
  className: string
  onClassNameChange: (value: string) => void
  files: File[]
  onFilesChange: (files: File[]) => void
  uploading: boolean
  progress: number
  disabled?: boolean
}

const ACCEPT = 'image/jpeg,image/png,image/webp,image/gif,image/bmp'

export function DatasetUploader({
  className,
  onClassNameChange,
  files,
  onFilesChange,
  uploading,
  progress,
  disabled = false,
}: DatasetUploaderProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const [localError, setLocalError] = useState<string | null>(null)

  const mergeFiles = useCallback(
    (incoming: FileList | File[]) => {
      setLocalError(null)
      const list = Array.from(incoming).filter((f) => f.type.startsWith('image/'))
      if (!list.length) {
        setLocalError('No valid image files were selected.')
        return
      }
      const existing = new Set(files.map((f) => `${f.name}-${f.size}-${f.lastModified}`))
      const next = [...files]
      for (const file of list) {
        const key = `${file.name}-${file.size}-${file.lastModified}`
        if (!existing.has(key)) next.push(file)
      }
      onFilesChange(next)
    },
    [files, onFilesChange],
  )

  const onChange = (event: ChangeEvent<HTMLInputElement>) => {
    if (event.target.files) mergeFiles(event.target.files)
    event.target.value = ''
  }

  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setDragging(false)
    if (disabled || uploading) return
    if (event.dataTransfer.files) mergeFiles(event.dataTransfer.files)
  }

  return (
    <section className="panel p-5" aria-labelledby="dataset-upload-heading">
      <div className="mb-4">
        <h2 id="dataset-upload-heading" className="font-display text-lg font-semibold text-ink">
          Upload new dataset
        </h2>
        <p className="mt-1 text-sm text-ink-muted">
          Upload labeled images for a single waste class. Retraining is not started automatically.
        </p>
      </div>

      <label className="mb-4 block text-sm font-medium text-ink" htmlFor="class-name">
        Target class
        <select
          id="class-name"
          value={className}
          onChange={(e) => onClassNameChange(e.target.value)}
          disabled={disabled || uploading}
          className="mt-1.5 w-full rounded-lg border border-border bg-white px-3 py-2.5 text-sm text-ink shadow-sm focus:border-brand"
        >
          {WASTE_CLASSES.map((c) => (
            <option key={c} value={c}>
              {titleCase(c)}
            </option>
          ))}
        </select>
      </label>

      <div
        role="button"
        tabIndex={0}
        onKeyDown={(e) => {
          if (disabled || uploading) return
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault()
            inputRef.current?.click()
          }
        }}
        onDragOver={(e) => {
          e.preventDefault()
          if (!disabled && !uploading) setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        onClick={() => !disabled && !uploading && inputRef.current?.click()}
        className={`flex min-h-40 cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-4 py-8 transition ${
          dragging ? 'border-brand bg-brand-soft' : 'border-border-strong bg-surface'
        } ${disabled || uploading ? 'pointer-events-none opacity-60' : 'hover:border-brand/50'}`}
      >
        <UploadCloud className="mb-2 h-8 w-8 text-brand" aria-hidden />
        <p className="font-medium text-ink">Drag & drop images</p>
        <p className="mt-1 text-sm text-ink-muted">Multiple files supported</p>
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPT}
          multiple
          className="sr-only"
          onChange={onChange}
          disabled={disabled || uploading}
        />
      </div>

      {files.length > 0 ? (
        <div className="mt-4">
          <div className="mb-2 flex items-center justify-between text-sm">
            <span className="font-medium text-ink">{files.length} file(s) selected</span>
            <button
              type="button"
              className="text-danger hover:underline"
              onClick={() => onFilesChange([])}
              disabled={uploading}
            >
              Clear all
            </button>
          </div>
          <ul className="max-h-40 space-y-1 overflow-y-auto rounded-lg border border-border bg-white p-2 text-sm">
            {files.map((file) => (
              <li key={`${file.name}-${file.lastModified}`} className="flex items-center gap-2 px-2 py-1 text-ink-muted">
                <FileImage className="h-4 w-4 shrink-0 text-brand" aria-hidden />
                <span className="truncate">{file.name}</span>
              </li>
            ))}
          </ul>
        </div>
      ) : null}

      {uploading ? (
        <div className="mt-4" aria-live="polite">
          <div className="mb-1 flex justify-between text-xs text-ink-muted">
            <span>Uploading…</span>
            <span>{progress}%</span>
          </div>
          <div className="h-2 overflow-hidden rounded-full bg-border">
            <div
              className="h-full rounded-full bg-brand transition-all duration-200"
              style={{ width: `${progress}%` }}
            />
          </div>
        </div>
      ) : null}

      {localError ? (
        <p className="mt-3 text-sm text-danger" role="alert">
          {localError}
        </p>
      ) : null}
    </section>
  )
}
