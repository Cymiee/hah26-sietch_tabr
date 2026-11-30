import { palette } from './palette'

const tones = Array.from({ length: 16 }, (_, index) => (
  index < 1 ? palette.ink : index < 7 ? palette.forest : palette.accent
))

function channelValues(offset: number) {
  return tones.map((tone) => Number.parseInt(tone.slice(offset, offset + 2), 16) / 255).join(' ')
}

export function PaletteFilter() {
  return (
    <svg className="palette-filter" width="0" height="0" aria-hidden="true" focusable="false">
      <defs>
        <filter id="equivox-palette" colorInterpolationFilters="sRGB">
          <feColorMatrix type="saturate" values="0" />
          <feComponentTransfer>
            <feFuncR type="discrete" tableValues={channelValues(1)} />
            <feFuncG type="discrete" tableValues={channelValues(3)} />
            <feFuncB type="discrete" tableValues={channelValues(5)} />
          </feComponentTransfer>
        </filter>
      </defs>
    </svg>
  )
}
