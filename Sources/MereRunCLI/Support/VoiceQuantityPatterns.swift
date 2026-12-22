enum VoiceQuantityPatterns {
    static let orderStatement = ##"\b(?:we|i) (?:don't|don’t|do not) need to order more (?<oldSkip>[A-Za-z]+(?: [A-Za-z]+){0,2}?)[.!]\s+(?:we|i) (?:actually )?need to order more (?<oldBuy>[A-Za-z]+(?: [A-Za-z]+){0,2}?)[.!]\s+(?<reversal>(?:no|nope)[,.]\s*(?:sorry[,.]\s*)?(?:the )?other way around)[.!]?(?=$|\s)"##
    static let orderRecap = ##"^(?:[. ]*um[, ]+)?(?:so that should all be taken care of[.!]\s+)?(?:(?:can|could|would) you )?(?:just )?(?:quickly )?(?:recap|read back|summari[sz]e)\b[^\r\n]*$"##
    static let orderConflict = ##"\b(?:instead|ignore|don't|do not|never mind|scratch that|except|unless|actually|if)\b"##
    static let hypotheticalOrder = ##"\b(?:if|whether|suppose|imagine|for example|said|asked)\b"##
    static let quantityStatement = ##"(?:^|[.!?]\s+)(?:and |then |also )?add (?:in )?(?<initial>(?:[1-9]|10|one|two|three|four|five|six|seven|eight|nine|ten|a|an)) (?<unit>(?:pairs|pair|bags|bag|boxes|box|packets|packet|sets|set|packs|pack|bundles|bundle|bottles|bottle)) of (?<name>[a-z]+(?: [a-z]+){0,3}?)(?: because [^.!?]{1,90})?[.!?]\s+(?:um[,]? |actually[,]? )?(?:better |let's )?make that (?<revised>(?:[1-9]|10|one|two|three|four|five|six|seven|eight|nine|ten|a|an)) (?<revisedUnit>(?:pairs|pair|bags|bag|boxes|box|packets|packet|sets|set|packs|pack|bundles|bundle|bottles|bottle))[.!]\s+(?:and |then |please )?(?:read|recap|list) (?:back )?the list(?: back)?(?: to me)?[.!?]?$"##
    static let quantityAssignment = ##"\b(?:put down|pack|list|add|bring|include|start with)\b"##
    static let quantityAmbiguity = ##"\b(?:never|not|don't|do not|instead|if|imagine|maybe|whether|replace)\b"##
    static let sentences = ##"(?<=[.!?])\s+"##
    static let number = ##"(?:[1-9]|10|one|two|three|four|five|six|seven|eight|nine|ten|a|an)"##
    static let counts = ["one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "a": 1, "an": 1]
    static let units = ["pair": "pairs", "bag": "bags", "box": "boxes", "packet": "packets", "set": "sets", "pack": "packs", "bundle": "bundles", "bottle": "bottles"]
    static let orderPronouns: Set<String> = ["all", "everything", "it", "that", "them", "these", "this", "those", "which"]
    static let quantityPronouns: Set<String> = ["them", "it", "that", "those"]
}
