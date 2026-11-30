import '@fontsource-variable/dm-sans'
import '@fontsource/instrument-serif/400.css'
import '@fontsource/instrument-serif/400-italic.css'
import './styles.css'
import { createRoot } from 'react-dom/client'
import { App } from './App'
import { palette } from './palette'

for (const [name, color] of Object.entries(palette)) {
  document.documentElement.style.setProperty(`--${name}`, color)
}

createRoot(document.getElementById('root')!).render(<App />)
