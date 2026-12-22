enum VoiceHistoryPatterns {
    static let restore = #"(?:^|\band )(?<evidence>(?:put|add|bring) (?:the )?(?<name>[A-Za-z]+(?: [A-Za-z]+){0,4}?) back (?:in|onto the list|on the list))[.!]?(?:$|(?=\s+[A-Z]))"#
    static let recap = #"^(?:(?:okay|so|and|then|now|please)[, ]+){0,3}(?:give me|provide|make) a list of what\b"#
    static let assignment = #"^(?<lead>[-*] +\*\*)(?<name>[A-Za-z]+(?: [A-Za-z]+){0,4})(?<ending>:\*\* You (?<first>[a-z]+(?: [a-z]+){1,6}?) and (?<second>[a-z]+(?: [a-z]+){1,6}?)\.)$"#
    static let review = #"^[-*] +A human editor will (?:perform|do) the final (?:review/oversight|review|oversight) for all (?:channels|groups|tasks|projects)\.$"#
    static let numeral = #"\b(?:[0-9]+|one|two|three|four|five|six|seven|eight|nine|ten) (?:channels|groups|tasks|projects)\b"#
    static let uncertainScope = #"\b(?:if|unless|whether|hypothetically|imagine)\b"#
    static let stop = #"\b(?:forget|drop|remove|except|instead|never mind|no wait|scratch that|maybe|if|whether|hypothetically|imagine)\b"#
    static let sentence = #"(?<=[.!?])\s+"#
    static let retracted = #"(?:^|[.!?]\s+)no(?:[,!.?]| )"#
    static let categories = #"(?:channels|groups|tasks|projects)"#
    static let action = #"[a-z]+(?: [a-z]+){1,6}?"#
    static let firstPerson = #"(?:i['’]ll|i will)"#
    static let returnUpdate = #"(?i:\bit['’]s not (?:going to|gonna) be the (?<old>(?:[0-9]{1,2}(?:st|nd|rd|th)|twenty[ -]seventh|twenty[ -]second|twenty[ -]fourth|twenty[ -]eighth|twenty[ -]first|twenty[ -]third|twenty[ -]fifth|twenty[ -]sixth|twenty[ -]ninth|thirty[ -]first|seventeenth|thirteenth|fourteenth|eighteenth|nineteenth|fifteenth|sixteenth|twentieth|thirtieth|eleventh|seventh|twelfth|second|fourth|eighth|first|third|fifth|sixth|ninth|tenth)),\s+it['’]ll be the (?<new>(?:[0-9]{1,2}(?:st|nd|rd|th)|twenty[ -]seventh|twenty[ -]second|twenty[ -]fourth|twenty[ -]eighth|twenty[ -]first|twenty[ -]third|twenty[ -]fifth|twenty[ -]sixth|twenty[ -]ninth|thirty[ -]first|seventeenth|thirteenth|fourteenth|eighteenth|nineteenth|fifteenth|sixteenth|twentieth|thirtieth|eleventh|seventh|twelfth|second|fourth|eighth|first|third|fifth|sixth|ninth|tenth)) and flying into )(?<city>[A-Z][a-z'-]+(?: [A-Z][a-z'-]+){0,3})[.!]?\s*$"#
    static let returnDate = #"\b(?:coming back|return(?:ing)?(?: flight)?) on (?:the )?(?<day>(?:[0-9]{1,2}(?:st|nd|rd|th)|twenty[ -]seventh|twenty[ -]second|twenty[ -]fourth|twenty[ -]eighth|twenty[ -]first|twenty[ -]third|twenty[ -]fifth|twenty[ -]sixth|twenty[ -]ninth|thirty[ -]first|seventeenth|thirteenth|fourteenth|eighteenth|nineteenth|fifteenth|sixteenth|twentieth|thirtieth|eleventh|seventh|twelfth|second|fourth|eighth|first|third|fifth|sixth|ninth|tenth))\b"#
    static let politeRecap = #"\bif you (?:would|could) (?:summari[sz]e|recap|read back) (?:this|that|it)\b"#
    static let destination = #"(?<origin>[A-Z][a-z'-]+(?: [A-Z][a-z'-]+){0,3}) to (?<previous>[A-Z][a-z'-]+(?: [A-Z][a-z'-]+){0,3})$"#
    static let itinerarySections = #"(?m)^\*\*(?:Outbound Flight|Return Flight):\*\*$"#
    static let flightFields = #"(?m)^\*   \*\*(Date|Route|Airline|Details|Price):\*\* (.+)$"#
    static let dayAtEnd = #"\b(?:[0-9]{1,2}(?:st|nd|rd|th)|twenty[ -]seventh|twenty[ -]second|twenty[ -]fourth|twenty[ -]eighth|twenty[ -]first|twenty[ -]third|twenty[ -]fifth|twenty[ -]sixth|twenty[ -]ninth|thirty[ -]first|seventeenth|thirteenth|fourteenth|eighteenth|nineteenth|fifteenth|sixteenth|twentieth|thirtieth|eleventh|seventh|twelfth|second|fourth|eighth|first|third|fifth|sixth|ninth|tenth)\s*$"#
    static let ordinals = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth", "eighteenth", "nineteenth", "twentieth", "twenty first", "twenty second", "twenty third", "twenty fourth", "twenty fifth", "twenty sixth", "twenty seventh", "twenty eighth", "twenty ninth", "thirtieth", "thirty first"]
}
