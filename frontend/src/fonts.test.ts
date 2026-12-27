import { readFileSync } from 'node:fs'
import { render, screen } from '@testing-library/react'
import { createElement } from 'react'
import { expect, it } from 'vitest'
import { Footer } from './shell/Footer'

const read = (file: string) => readFileSync(file, 'utf8').replaceAll('\r\n', '\n')
const packages: [string, string][] = [['Instrument Sans', 'instrument-sans'], ['Geist Mono', 'geist-mono']]

it('publishes the licence of each font word for word', () => {
  const parts = read('public/font-licenses.txt').split(/^==== (.+) ====$/m)
  expect(parts).toHaveLength(1 + 2 * packages.length)
  for (const [index, [name, folder]] of packages.entries()) {
    const place = `node_modules/@fontsource-variable/${folder}`
    const { version } = JSON.parse(read(`${place}/package.json`))
    const [title, text] = parts.slice(1 + 2 * index)
    expect(title).toBe(`${name} (@fontsource-variable/${folder} ${version})`)
    expect(text.trim()).toBe(read(`${place}/LICENSE`).trim())
    expect(text).toContain('SIL OPEN FONT LICENSE Version 1.1')
  }
})

it('publishes the licence of scikit-learn word for word and links to it beside the note', () => {
  expect(read('public/scikit-learn-license.txt')).toBe(read('../data/changelog/LICENSE-scikit-learn'))
  render(createElement(Footer))
  const link = screen.getByRole('link', { name: 'Licence of scikit-learn' })
  expect(link).toHaveAttribute('href', '/scikit-learn-license.txt')
  expect(link.closest('p')).toHaveTextContent('Not affiliated with scikit-learn.')
})
