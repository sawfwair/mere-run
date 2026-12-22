enum PackingListPatterns {
    static let sentence = #"(?<=[.!?])\s+"#
    static let remove = #"^(?:(?:ok(?:ay)?|and|so|then|please)[, ]+){0,4}(?:(?:can|could|would) you )?(?:remove|leave off) all (?:the )?(?<category>shoes|footwear) (?:from|off) (?:the|my|our) (?:packing )?(?:list|checklist)[.?!]?$"#
    static let recap = #"^(?:(?:ok(?:ay)?|and|so|then|please)[, ]+){0,4}(?:(?:can|could|would) you )?(?:just )?(?:read (?:back|out)|recap|summari[sz]e|(?:tell|give|show) me)\b.*\b(?:final|latest|updated|current) (?:packing (?:details|list)|details|list|checklist)\b"#
    static let conditions = #"\b(?:if|unless|except|maybe|instead|hypothetically|whether|only|never mind|scratch that|add|put|include|keep|leave|bring|pack|retain|track|replace|swap|forget|reconsider)\b"#
    static let reported = #"\b(?:(?:they|she|he|a note|the note) (?:said|says|told)|ask whether|should i)\b"#
    static let item = #"^(?<item>(?:(?:\d{1,2}|a|one|two|three|four) pairs? of )?(?:running |walking |hiking |winter |rain |house |dress |gym |my |his |her |their ){0,2}(?:footwear|shoes?|sneakers?|trainers?|running shoes?|runner[’\']?s? shoes?|boots?|slippers?|sandals?|flip[- ]flops?|high heels?|loafers?|cleats?|ballet flats?))(?: \(for (?:my |our |the )?(?:husband|wife|partner|child|son|daughter|kids|children)\))?\.?$"#
    static let footwearReference = #"\b(?:footwear|shoes?|sneakers?|trainers?|running shoes?|runner[’\']?s? shoes?|boots?|slippers?|sandals?|flip[- ]flops?|high heels?|loafers?|cleats?|ballet flats?)\b"#
    static let removed = #"^(?:Note: )?All (?:the )?(?:shoes|footwear) (?:have been|has been|are|is) (?:removed|excluded|left off) (?:from |of )?(?:the|your) (?:packing )?list(?: as requested)?[.!]?$"#
    static let heading = #"^\*\*(?:Items to Pack|Packing List|Packing Checklist):?\*\*:?$"#
    static let otherHeading = #"^\*\*[^*]+\*\*:?$"#
    static let bullet = #"^(?:[-*]) +(?<text>[^*].*)$"#
}
