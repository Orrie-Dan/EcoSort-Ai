import { useCallback, useRef, useState, type ChangeEvent, type DragEvent } from 'react'
import { ImagePlus } from 'lucide-react'

interface ImageUploaderProps {
  file: File | null
  previewUrl: string | null
  disabled?: boolean
  onFileSelect: (file: File | null) => void
}

const ACCEPT = 'image/jpeg,image/png,image/webp,image/gif,image/bmp'
const MAX_BYTES = 15 * 1024 * 1024

function formatSize(bytes: number): string {
  return bytes >= 1024 * 1024
    ? `${(bytes / (1024 * 1024)).toFixed(1)} MB`
    : `${Math.round(bytes / 1024)} KB`
}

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
        setLocalError('That file isn’t an image. Use a JPEG, PNG or WebP photo.')
        return
      }
      if (next.size > MAX_BYTES) {
        setLocalError(`That image is ${formatSize(next.size)}. The limit is 15 MB.`)
        return
      }
      onFileSelect(next)
    },
    [onFileSelect],
  )

  const openPicker = () => {
    if (!disabled) inputRef.current?.click()
  }

  const onChange = (event: ChangeEvent<HTMLInputElement>) => {
    validateAndSet(event.target.files?.[0])
    event.target.value = ''
  }

  const dragHandlers = {
    onDragOver: (e: DragEvent<HTMLDivElement>) => {
      e.preventDefault()
      if (!disabled) setDragging(true)
    },
    onDragLeave: () => setDragging(false),
    onDrop: (e: DragEvent<HTMLDivElement>) => {
      e.preventDefault()
      setDragging(false)
      if (!disabled) validateAndSet(e.dataTransfer.files?.[0])
    },
  }

  return (
    <div>
      <input
        ref={inputRef}
        type="file"
        accept={ACCEPT}
        className="sr-only"
        onChange={onChange}
        disabled={disabled}
        tabIndex={-1}
        aria-hidden
      />

      {previewUrl && file ? (
        <div {...dragHandlers}>
          <div
            className={`card flex aspect-[4/3] items-center justify-center overflow-hidden transition-shadow ${
              dragging ? 'ring-2 ring-blue' : ''
            }`}
          >
            <img
              src={previewUrl}
              alt={`Photo to classify: ${file.name}`}
              className={`h-full w-full object-contain transition-opacity duration-300 ${disabled ? 'opacity-60' : ''}`}
            />
          </div>
          <div className="mt-3 flex items-center justify-between gap-3 px-1">
            <p className="min-w-0 truncate text-[13px] text-label-2">
              {file.name} · {formatSize(file.size)}
            </p>
            <div className="flex shrink-0 items-center gap-4">
              <button type="button" className="btn-plain" onClick={openPicker} disabled={disabled}>
                Replace
              </button>
              <button
                type="button"
                className="btn-plain text-red"
                onClick={() => onFileSelect(null)}
                disabled={disabled}
              >
                Remove
              </button>
            </div>
          </div>
        </div>
      ) : (
        <div
          {...dragHandlers}
          className={`card flex aspect-[4/3] flex-col items-center justify-center gap-4 px-6 text-center transition-colors duration-200 ${
            dragging ? 'bg-raised ring-2 ring-blue' : ''
          } ${disabled ? 'opacity-40' : ''}`}
        >
          <ImagePlus className="h-10 w-10 text-label-3" strokeWidth={1.25} aria-hidden />
          <div>
            <p className="headline">Add a photo of the item</p>
            <p className="footnote mt-1">Drag it here, or choose a file. JPEG, PNG or WebP, up to 15 MB.</p>
          </div>
          <button type="button" className="btn-secondary" onClick={openPicker} disabled={disabled}>
            Choose Photo
          </button>
        </div>
      )}

      {localError ? (
        <p className="mt-3 px-1 text-[13px] text-red" role="alert">
          {localError}
        </p>
      ) : null}
    </div>
  )
}
