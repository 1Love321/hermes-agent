import { createContext } from 'react'

/** The one tooltip open in the tray at a time. The tray owns it so Escape closes a tip (the
 *  header's × or any card's ×) before it closes the tray. A card rendered outside the tray keeps
 *  its tip uncontrolled. */
export interface TrayTipState {
  openId: null | string
  setOpenId: (id: null | string) => void
}

export const TrayTipContext = createContext<TrayTipState | null>(null)
