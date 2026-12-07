-- Leaves formulas as TeX in the HTML (pandoc would otherwise turn them into simplified HTML and keep
-- what it cannot convert as raw text with a warning). katex_render.js renders them.
local function esc(s)
  return (s:gsub('&', '&amp;'):gsub('<', '&lt;'):gsub('>', '&gt;'))
end
function Math(m)
  local kind = (m.mathtype == 'DisplayMath') and 'display' or 'inline'
  local open, close = '\\(', '\\)'
  if kind == 'display' then open, close = '\\[', '\\]' end
  return pandoc.RawInline('html', '<span class="math ' .. kind .. '">' .. open .. esc(m.text) .. close .. '</span>')
end
