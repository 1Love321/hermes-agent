import { use, useEffect, useId, useState } from 'react'

import { Button } from '@/components/ui/button'
import { PixelIcon } from '@/components/ui/pixel-icon'
import { HOVERABLE_TIP_DELAY_MS, Tip } from '@/components/ui/tooltip'
import { openExternalLink } from '@/lib/external-link'
import { X } from '@/lib/icons'
import { Codecs, persistentAtom } from '@/lib/persisted'

import { useDiscoveryCopy } from './discovery-copy'
import { TrayTipContext } from './tray-tip-context'

/** Placeholder mobile app download link until the production store URL is ready. */
export const MOBILE_APP_DOWNLOAD_URL = 'https://google.com'

const MOBILE_QR_DISMISSED_KEY = 'hermes.desktop.notificationTray.mobileQrDismissed.v1'

/** Whether the person dismissed the tray's pinned mobile-app QR strip in this browser. */
export const $trayMobileQrDismissed = persistentAtom<boolean>(MOBILE_QR_DISMISSED_KEY, false, Codecs.bool)

/** Reusable QR payload any notification tray card or pinned tray strip can render. */
export interface TrayCardQr {
  /** Destination URL encoded into the QR code (must be `https:`). */
  url: string
  /** Accessible description for the rendered QR graphic. */
  label: string
  /** Optional short scan hint beside the code. */
  caption?: string
}

/** Accepts only clean `https:` URLs without embedded credentials so untrusted schemes never encode. */
export function safeQrUrl(raw: string | null | undefined): string | null {
  if (!raw) {
    return null
  }

  let parsed: URL

  try {
    parsed = new URL(raw.trim())
  } catch {
    return null
  }

  if (parsed.protocol !== 'https:' || parsed.username || parsed.password) {
    return null
  }

  return parsed.toString()
}

async function encodeQrDataUrl(url: string, size: number): Promise<string> {
  // Lazy: the QR encoder loads only when a QR surface mounts.
  const QRCode = await import('qrcode')

  return QRCode.toDataURL(url, { errorCorrectionLevel: 'M', margin: 2, width: size * 2 })
}

/** Crisp 2x scannable QR graphic on a light quiet-zone tile so phone cameras scan reliably in both themes. */
export function TrayQrCode({ label, size = 84, url }: { label: string; size?: number; url: string }) {
  const safeUrl = safeQrUrl(url)
  const [encoded, setEncoded] = useState<{ dataUrl: string; key: string } | null>(null)
  const cacheKey = safeUrl ? `${safeUrl}|${size}` : null

  useEffect(() => {
    if (!safeUrl || !cacheKey) {
      setEncoded(null)

      return
    }

    let cancelled = false

    void encodeQrDataUrl(safeUrl, size)
      .then(dataUrl => {
        if (!cancelled) {
          setEncoded({ dataUrl, key: cacheKey })
        }
      })
      .catch(() => {
        if (!cancelled) {
          setEncoded(null)
        }
      })

    return () => {
      cancelled = true
    }
  }, [cacheKey, safeUrl, size])

  if (!safeUrl) {
    return null
  }

  const dataUrl = encoded?.key === cacheKey ? encoded.dataUrl : null

  return (
    <span
      className="discovery-tray-qr-frame"
      data-slot="tray-qr-frame"
      style={{ blockSize: `${size}px`, inlineSize: `${size}px` }}
    >
      {dataUrl ? (
        <img
          alt={label}
          className="discovery-tray-qr-image"
          decoding="async"
          height={size}
          src={dataUrl}
          width={size}
        />
      ) : (
        <span aria-hidden className="discovery-tray-qr-placeholder" />
      )}
    </span>
  )
}

/** Inline QR attachment rendered inside a `TrayCard` whenever `data.qr` is provided. */
export function TrayQrAttachment({ qr }: { qr: TrayCardQr }) {
  const safeUrl = safeQrUrl(qr.url)

  if (!safeUrl) {
    return null
  }

  return (
    <div className="discovery-tray-card-qr" data-slot="tray-card-qr">
      <TrayQrCode label={qr.label} size={84} url={safeUrl} />
      {qr.caption && <p className="discovery-tray-card-qr-caption">{qr.caption}</p>}
    </div>
  )
}

export interface TrayQrPromoProps {
  /** Action link label (opens the destination externally). */
  actionLabel?: string
  /** Whether a hover/focus × button dismisses the strip. */
  dismissible?: boolean
  headline: string
  /** Accessible label for the QR code image. */
  qrLabel: string
  onDismiss?: () => void
  onOpenLink?: () => void
  summary: string
  url: string
}

/** Reusable pinned QR promo strip for the notifications tray (default: mobile app download). */
export function TrayQrPromo({
  actionLabel,
  dismissible = true,
  headline,
  onDismiss,
  onOpenLink,
  qrLabel,
  summary,
  url
}: TrayQrPromoProps) {
  const copy = useDiscoveryCopy()
  const tip = use(TrayTipContext)
  const tipId = useId()
  const safeUrl = safeQrUrl(url)

  if (!safeUrl) {
    return null
  }

  const openLink = () => {
    onOpenLink?.()
    openExternalLink(safeUrl)
  }

  return (
    <aside aria-label={headline} className="discovery-tray-qr-promo" data-slot="tray-qr-promo">
      <TrayQrCode label={qrLabel} size={76} url={safeUrl} />
      <div className="discovery-tray-qr-promo-body">
        <div className="discovery-tray-qr-promo-head">
          <span aria-hidden className="discovery-tray-qr-promo-glyph">
            <PixelIcon name="smartphone" />
          </span>
          <h3 className="discovery-tray-qr-promo-title">{headline}</h3>
        </div>
        <p className="discovery-tray-qr-promo-summary">{summary}</p>
        {actionLabel && (
          <button
            className="discovery-tray-card-cta discovery-tray-qr-promo-link"
            data-emphasis="tertiary"
            onClick={openLink}
            type="button"
          >
            {actionLabel}
            <PixelIcon className="discovery-tray-card-cta-external" name="external-link" />
            <span className="sr-only">{` (${copy.tray.opensInNewTab})`}</span>
          </button>
        )}
      </div>
      {dismissible && onDismiss && (
        <Tip
          delayDuration={HOVERABLE_TIP_DELAY_MS}
          label={copy.tray.dismissNotification}
          onOpenChange={tip ? next => tip.setOpenId(next ? tipId : null) : undefined}
          open={tip ? tip.openId === tipId : undefined}
        >
          <Button
            aria-label={copy.tray.dismissNamed(headline)}
            className="discovery-tray-card-clear"
            onClick={onDismiss}
            size="icon-xs"
            variant="ghost"
          >
            <X />
          </Button>
        </Tip>
      )}
    </aside>
  )
}
