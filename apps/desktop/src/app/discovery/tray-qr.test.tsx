import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $trayCleared, $traySeen } from '@/store/notification-tray'

import { discoveryCopy } from './discovery-copy'
import { NotificationBell } from './notification-tray'
import { TrayCard } from './tray-items'
import { $trayMobileQrDismissed, MOBILE_APP_DOWNLOAD_URL, safeQrUrl, TrayQrAttachment, TrayQrCode, TrayQrPromo } from './tray-qr'

vi.mock('qrcode', () => ({
  toDataURL: vi.fn(async (url: string) => `data:image/png;base64,QR:${encodeURIComponent(url)}`)
}))

const copy = discoveryCopy('en')

beforeEach(() => {
  window.localStorage.clear()
  $traySeen.set([])
  $trayCleared.set([])
  $trayMobileQrDismissed.set(false)
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('notification tray QR code', () => {
  it('accepts only https URLs without credentials', () => {
    expect(safeQrUrl('https://google.com')).toBe('https://google.com/')
    expect(safeQrUrl('http://google.com')).toBeNull()
    expect(safeQrUrl('javascript:alert(1)')).toBeNull()
    expect(safeQrUrl('https://user:pass@google.com')).toBeNull()
  })

  it('renders the mobile app QR strip in the tray without lighting the bell unread dot, and dismisses cleanly', async () => {
    const openExternal = vi.fn()
    vi.stubGlobal('hermesDesktop', { openExternal })

    render(
      <MemoryRouter>
        <NotificationBell />
      </MemoryRouter>
    )

    const bell = screen.getByRole('button', { name: copy.tray.title })
    expect(bell.getAttribute('aria-description')).toBeNull()

    fireEvent.click(bell)
    const tray = screen.getByRole('dialog', { name: copy.tray.title })
    const promo = within(tray).getByRole('complementary', { name: copy.mobileApp.title })
    const img = await within(promo).findByRole('img', { name: copy.mobileApp.qrLabel })
    expect(img.getAttribute('src')).toContain(encodeURIComponent('https://google.com/'))

    fireEvent.click(within(promo).getByRole('button', { name: new RegExp(copy.mobileApp.action) }))
    expect(openExternal).toHaveBeenCalledWith(new URL(MOBILE_APP_DOWNLOAD_URL).toString())
    await waitFor(() => expect(window.document.activeElement).toBe(bell))

    // Reopen and dismiss the promo strip: focus moves into the scroll list, persistence writes to localStorage, and empty state remains intact.
    fireEvent.click(bell)
    const reopenedTray = screen.getByRole('dialog', { name: copy.tray.title })
    const reopenedPromo = within(reopenedTray).getByRole('complementary', { name: copy.mobileApp.title })
    fireEvent.click(within(reopenedPromo).getByRole('button', { name: copy.tray.dismissNamed(copy.mobileApp.title) }))

    expect($trayMobileQrDismissed.get()).toBe(true)
    expect(window.localStorage.getItem('hermes.desktop.notificationTray.mobileQrDismissed.v1')).toBe('true')
    expect(window.document.activeElement).toBe(reopenedTray.querySelector('[data-slot="tray-scroll"]'))
    expect(within(reopenedTray).queryByRole('complementary', { name: copy.mobileApp.title })).toBeNull()
    expect(within(reopenedTray).getByText(copy.tray.empty)).toBeTruthy()
  })

  it('suppresses rendering for non-https URLs across TrayQrCode, TrayQrAttachment, and TrayQrPromo', () => {
    const { container } = render(
      <>
        <TrayQrCode label="Bad" url="javascript:alert(1)" />
        <TrayQrAttachment qr={{ label: 'Bad', url: 'http://example.com' }} />
        <TrayQrPromo headline="Bad" qrLabel="Bad" summary="Bad" url="ftp://example.com" />
      </>
    )

    expect(container.textContent).toBe('')
    expect(container.querySelector('img')).toBeNull()
  })

  it('renders a reusable inline QR attachment inside any TrayCard when data.qr is provided', async () => {
    render(
      <TrayCard
        data={{
          category: 'mobile',
          headline: 'Connect your phone',
          qr: {
            caption: 'Scan to open on mobile',
            label: 'Mobile QR code',
            url: 'https://google.com'
          },
          summary: 'Use Hermes anywhere'
        }}
        unseen={false}
      />
    )

    await waitFor(() => {
      expect(screen.getByRole('img', { name: 'Mobile QR code' })).toBeTruthy()
    })
    expect(screen.getByText('Scan to open on mobile')).toBeTruthy()
  })
})
