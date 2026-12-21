-- The asciidoc reader maps `<<<` to a Div with class "page-break"
-- containing a HorizontalRule. Pandoc's AST has no page-break concept,
-- so the docx writer would render it as a horizontal line, not a break.
-- This filter substitutes a real Word page break.
function Div(el)
  if el.classes:includes('page-break') then
    return pandoc.RawBlock('openxml',
      '<w:p><w:r><w:br w:type="page"/></w:r></w:p>')
  end
end

-- The template's Heading 1 style is auto-numbered ("1 INTRODUCTION"). As in
-- the template, the front matter (ABSTRACT, SANTRAUKA, the glossary) and the
-- appendices ("APPENDIX A. ...") are not numbered: emit them with numbering
-- switched off (numId 0), keeping the heading's identifier as a bookmark so
-- cross-references such as <<app-code,Appendix A>> still resolve.
-- "905" is the template's style id for Heading 1 (raw XML is not remapped).
local function escape(s)
  return (s:gsub('&', '&amp;'):gsub('<', '&lt;'):gsub('>', '&gt;'))
end

local unnumbered = { ABSTRACT = true, SANTRAUKA = true,
                     ['GLOSSARY OF TERMS AND ABBREVIATIONS'] = true }
local bookmark_id = 90000

function Header(el)
  if el.level ~= 1 then return nil end
  local title = pandoc.utils.stringify(el)
  if unnumbered[title] or title:match('^APPENDIX') then
    local bm_start, bm_end = '', ''
    if el.identifier ~= '' then
      bookmark_id = bookmark_id + 1
      bm_start = '<w:bookmarkStart w:id="' .. bookmark_id .. '" w:name="' ..
                 escape(el.identifier) .. '"/>'
      bm_end = '<w:bookmarkEnd w:id="' .. bookmark_id .. '"/>'
    end
    return pandoc.RawBlock('openxml',
      '<w:p><w:pPr><w:pStyle w:val="905"/><w:numPr><w:ilvl w:val="0"/>' ..
      '<w:numId w:val="0"/></w:numPr></w:pPr>' .. bm_start ..
      '<w:r><w:t xml:space="preserve">' .. escape(title) .. '</w:t></w:r>' ..
      bm_end .. '</w:p>')
  end
end
