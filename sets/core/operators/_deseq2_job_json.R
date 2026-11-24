# JSON for the script-entry protocol. The pinned DESeq2 image has no JSON package.
decode_json_string <- function(token) {
  text <- substr(token, 2L, nchar(token) - 1L)
  parts <- regmatches(text, gregexpr(r"{[^\\]+|\\u[0-9a-fA-F]{4}(?:\\u[0-9a-fA-F]{4})?|\\.}",
                                   text, perl = TRUE))[[1L]]
  escapes <- setNames(c('"', "\\", "/", "\b", "\f", "\n", "\r", "\t"),
                      c('"', "\\", "/", "b", "f", "n", "r", "t"))
  paste(vapply(parts, function(part) {
    if (!startsWith(part, "\\")) return(part)
    if (!startsWith(part, "\\u")) return(unname(escapes[[substring(part, 2L)]]))
    points <- strtoi(substring(strsplit(substring(part, 2L), "\\", fixed = TRUE)[[1L]], 2L), 16L)
    if (length(points) == 2L && points[1L] >= 0xD800 && points[1L] <= 0xDBFF) {
      points <- 0x10000 + (points[1L] - 0xD800) * 0x400 + points[2L] - 0xDC00
    }
    intToUtf8(points)
  }, ""), collapse = "")
}

read_job_json <- function(path) {
  text <- paste(readLines(path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  pattern <- r"{"(?:[^"\\]|\\.)*"|[{}\[\],:]|true|false|null|-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?}"
  tokens <- regmatches(text, gregexpr(pattern, text, perl = TRUE))[[1L]]
  index <- 1L
  take <- function() {
    token <- tokens[[index]]
    index <<- index + 1L
    token
  }
  read_value <- function() {
    token <- take()
    if (token == "null") return(NULL)
    if (token == "true") return(TRUE)
    if (token == "false") return(FALSE)
    if (startsWith(token, '"')) return(decode_json_string(token))
    if (!token %in% c("{", "[")) return(as.numeric(token))

    object <- token == "{"
    close <- if (object) "}" else "]"
    values <- list()
    if (tokens[[index]] == close) {
      take()
      return(values)
    }
    repeat {
      if (object) {
        key <- decode_json_string(take())
        stopifnot(take() == ":")
        values[key] <- list(read_value())
      } else {
        values[length(values) + 1L] <- list(read_value())
      }
      sep <- take()
      if (sep == close) return(values)
      stopifnot(sep == ",")
    }
  }
  value <- read_value()
  stopifnot(index == length(tokens) + 1L)
  value
}

write_result_json <- function(result, path) {
  quote_json <- function(text) {
    points <- utf8ToInt(enc2utf8(text))
    chars <- intToUtf8(points, multiple = TRUE)
    chars[points == 34L] <- '\\"'
    chars[points == 92L] <- "\\\\"
    control <- points < 32L
    chars[control] <- sprintf("\\u%04x", points[control])
    paste0('"', paste(chars, collapse = ""), '"')
  }
  encode <- function(value) {
    if (is.null(value)) return("null")
    if (is.list(value)) {
      items <- vapply(value, encode, "")
      if (is.null(names(value))) return(paste0("[", paste(items, collapse = ","), "]"))
      fields <- paste0(vapply(names(value), quote_json, ""), ":", items)
      return(paste0("{", paste(fields, collapse = ","), "}"))
    }
    if (is.character(value)) return(quote_json(value))
    if (is.logical(value)) return(if (value) "true" else "false")
    sprintf("%.17g", value)
  }
  writeLines(encode(result), path, useBytes = TRUE)
}
