import { useCallback, useRef, useState, type ChangeEvent, type DragEvent } from 'react'
import { WASTE_CLASSES } from '../../types/model'
import { binForMaterial } from '../../theme'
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
  const locked = disabled || uploading

  const mergeFiles = useCallback(
    (incoming: FileList | File[]) => {
      setLocalError(null)
      const list = Array.from(incoming).filter((f) => f.type.startsWith('image/'))
      if (!list.length) {
        setLocalError('None of those files are images.')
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
    if (!locked && event.dataTransfer.files) mergeFiles(event.dataTransfer.files)
  }

  return (
    <section aria-labelledby="dataset-upload-heading" className="space-y-6">
      <div>
        <h2 id="dataset-upload-heading" className="section-label">
          Material
        </h2>
        <div
          className="grid grid-cols-3 gap-1 rounded-[var(--radius-control)] bg-card p-1"
          role="radiogroup"
          aria-label="Material for these images"
        >
          {WASTE_CLASSES.map((c) => {
            const selected = className === c
            return (
              <button
                key={c}
                type="button"
                role="radio"
                aria-checked={selected}
                onClick={() => onClassNameChange(c)}
                disabled={locked}
                className={`flex items-center justify-center gap-2 rounded-[8px] px-3 py-2 text-[14px] transition-colors duration-150 disabled:opacity-40 ${
                  selected ? 'bg-pressed font-medium text-label' : 'text-label-2 hover:text-label'
                }`}
              >
                <span className="dot" style={{ background: binForMaterial(c).color }} aria-hidden />
                {titleCase(c)}
              </button>
            )
          })}
        </div>
      </div>

      <div>
        <h3 className="section-label">Images</h3>
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPT}
          multiple
          className="sr-only"
          onChange={onChange}
          disabled={locked}
          tabIndex={-1}
          aria-hidden
        />
        <div
          onDragOver={(e) => {
            e.preventDefault()
            if (!locked) setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={onDrop}
          className={`card flex flex-col items-center px-6 py-8 text-center transition-colors duration-200 ${
            dragging ? 'bg-raised ring-2 ring-blue' : ''
          } ${locked ? 'opacity-40' : ''}`}
        >
          <p className="headline">Add labeled images</p>
          <p className="footnote mt-1">
            Drag images here, or choose files. All of them should be {titleCase(className)}.
          </p>
          <button
            type="button"
            className="btn-secondary mt-4"
            onClick={() => inputRef.current?.click()}
            disabled={locked}
          >
            Choose Images
          </button>
        </div>

        {files.length > 0 ? (
          <div className="mt-4">
            <div className="mb-2 flex items-center justify-between px-4">
              <span className="footnote">
                {files.length} {files.length === 1 ? 'image' : 'images'} selected
              </span>
              <button
                type="button"
                className="btn-plain text-[13px] text-red"
                onClick={() => onFilesChange([])}
                disabled={uploading}
              >
                Clear
              </button>
            </div>
            <ul className="group-list max-h-52 overflow-y-auto">
              {files.map((file) => (
                <li key={`${file.name}-${file.lastModified}`} className="group-row min-h-10 py-2 text-[14px]">
                  <span className="truncate">{file.name}</span>
                  <span>{Math.round(file.size / 1024)} KB</span>
                </li>
              ))}
            </ul>
          </div>
        ) : null}

        {uploading ? (
          <div className="mt-4 px-1" aria-live="polite">
            <div className="progress">
              <div style={{ width: `${progress}%` }} />
            </div>
            <p className="footnote mt-2">Uploading… {progress}%</p>
          </div>
        ) : null}

        {localError ? (
          <p className="mt-3 px-1 text-[13px] text-red" role="alert">
            {localError}
          </p>
        ) : null}
      </div>
    </section>
  )
}
