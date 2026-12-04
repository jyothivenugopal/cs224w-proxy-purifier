-- Adapt the article's print figures and inline code for copying into Medium.
local manuscript = assert(io.open(PANDOC_STATE.input_files[1], "r"))
local alt, pending = {}, nil
local equation = "medium/proxy-equation.png"
local equation_used = false
local equation_caption
for line in manuscript:lines() do
  local description = line:match("^%% Alt text [^:]+: (.+)$")
  local caption = line:match("^%% Caption for Medium: (.+)$")
  if caption then
    equation_caption = caption
  elseif description then
    assert(not pending, "Previous alt text has no figure")
    pending = description
  elseif pending then
    local image = line:match("\\includegraphics.-{([^{}]+)}")
    if line == "\\[" then image = equation end
    if image then
      alt[image], pending = pending, nil
    end
  end
end
manuscript:close()
assert(not pending, "Last alt text has no figure")

function Code(code)
  code.text = code.text:gsub(utf8.char(0xA0), " ")
  return code
end

-- Line ranges can start inside a Python function or class. Keep full listings intact.
function CodeBlock(block)
  if not block.attributes.firstline then return end
  local indent = block.text:match("^( +)")
  if not indent then return end
  for line in block.text:gmatch("[^\n]+") do
    if line:find("%S") then
      local spaces = line:match("^( *)")
      if #spaces < #indent then indent = spaces end
    end
  end
  if #indent > 0 then
    block.text = block.text:sub(#indent + 1):gsub("\n" .. indent, "\n")
    return block
  end
end

function Image(image)
  local description = assert(alt[image.src], "Missing alt text for " .. image.src)
  image.caption = {pandoc.Str(description)}
  image.src = image.src:gsub("%.pdf$", ".png")
  return image
end

function Para(block)
  local expr = block.content[1]
  if #block.content == 1 and expr.t == "Math" and expr.mathtype == "DisplayMath" then
    assert(not equation_used, "Add a matching PNG before exporting another display equation")
    equation_used = true
    local description = assert(alt[equation], "Missing equation description")
    assert(equation_caption and equation_caption ~= description, "Give the equation its own caption")
    local image = pandoc.Image({pandoc.Str(description)}, equation)
    return pandoc.Figure({pandoc.Plain({image})}, {pandoc.Plain({pandoc.Str(equation_caption)})})
  end
end
