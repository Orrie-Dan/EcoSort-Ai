import { useCallback, useRef, useState, type DragEvent, type ChangeEvent } from 'react'
import { ImagePlus, Upload } from 'lucide-react'

interface ImageUploaderProps {
  file: File | null
  previewUrl: string | null
  disabled?: boolean
  onFileSelect: (file: File | null) => void
}

const ACCEPT = 'image/jpeg,image/png,image/webp,image/gif,image/bmp'

export function ImageUploader({
  file,
  previewUrl,
  disabled = false,
  onFileSelect,
}: ImageUploaderProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [dragging, setDragging] = useState(false)
  const [localError, setLocalError] = useState<string | null>(null)

  const validateAndSet = useCallback(
    (next: File | undefined) => {
      setLocalError(null)
      if (!next) {
        onFileSelect(null)
        return
      }
      if (!next.type.startsWith('image/')) {
        setLocalError('Please upload an image file (JPEG, PNG, WebP, etc.).')
        return
      }
      if (next.size > 15 * 1024 * 1024) {
        setLocalError('Image is too large. Maximum size is 15 MB.')
        return
      }
      onFileSelect(next)
    },
    [onFileSelect],
  )

  const onChange = (event: ChangeEvent<HTMLInputElement>) => {
    validateAndSet(event.target.files?.[0])
  }

  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault()
    setDragging(false)
    if (disabled) return
    validateAndSet(event.dataTransfer.files?.[0])
  }

  return (
    <div className="space-y-3">
      <div
        role="button"
        tabIndex={0}
        aria-disabled={disabled}
        onKeyDown={(e) => {
          if (disabled) return
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault()
            inputRef.current?.click()
          }
        }}
        onDragOver={(e) => {
          e.preventDefault()
          if (!disabled) setDragging(true)
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={onDrop}
        onClick={() => !disabled && inputRef.current?.click()}
        className={`relative flex min-h-56 cursor-pointer flex-col items-center justify-center overflow-hidden rounded-xl border-2 border-dashed px-4 py-8 transition ${
          dragging
            ? 'border-brand bg-brand-soft'
            : 'border-border-strong bg-surface hover:border-brand/50'
        } ${disabled ? 'pointer-events-none opacity-60' : ''}`}
      >
        {previewUrl ? (
          <img
            src={previewUrl}
            alt={file?.name ? `Preview of ${file.name}` : 'Selected waste image preview'}
            className="max-h-64 w-full object-contain"
          />
        ) : (
          <>
            <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-full bg-brand-soft text-brand">
              <ImagePlus className="h-6 w-6" aria-hidden />
            </div>
            <p className="font-medium text-ink">Drop a waste image here</p>
            <p className="mt-1 text-sm text-ink-muted">or click to browse · JPEG, PNG, WebP</p>
          </>
        )}
        <input
          ref={inputRef}
          type="file"
          accept={ACCEPT}
          className="sr-only"
          onChange={onChange}
          disabled={disabled}
        />
      </div>

      {file ? (
        <div className="flex flex-wrap items-center justify-between gap-2 text-sm text-ink-muted">
          <span className="truncate">
            <Upload className="mr-1.5 inline h-4 w-4" aria-hidden />
            {file.name} · {(file.size / 1024).toFixed(1)} KB
          </span>
          <button
            type="button"
            className="text-sm font-medium text-danger hover:underline"
            onClick={() => onFileSelect(null)}
            disabled={disabled}
          >
            Remove
          </button>
        </div>
      ) : null}

      {localError ? (
        <p className="text-sm text-danger" role="alert">
          {localError}
        </p>
      ) : null}
    </div>
  )
}
