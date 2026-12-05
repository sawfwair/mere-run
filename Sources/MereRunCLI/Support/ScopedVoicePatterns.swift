enum ScopedVoicePatterns {
    static let groupBoundary = ##"(?<=[?!])\s+|(?<=\.)\s+(?=(?:[A-Z]|[0-9]))"##
    static let groupScope = ##"^(?<evidence>(?:(?:and|so|then|and then|also|okay|alright|all right|um|uh)[, ]+){0,3}(?:please[, ]+)?(?:(?:can|could|would|will) you(?: please)? |(?:i need|i want|i'd like|i would like)(?: you)? to )?(?:move|re-?schedule|shift|delay|push|remove|delete|cancell?|drop|replace|swap|change|update) (?:all|each|every|both|the entire|the whole)\b (?<subject>[^.!?]{1,159}))[.!?]?$"##
    static let groupObjects = ##"^(?:of (?:them|those|these)\b|(?:of )?(?:(?:the|my|our|your|their|those|these) )?(?:(?!(?:at|on|in|of|for|from|or|and|about|by|with|to)\b)[\w'-]+ ){0,3}(?:ones?|meetings?|events?|appointments?|bookings?|reservations?|entr(?:y|ies)|items?|orders?|dates?|reminders?|tasks?|names?|lists?|schedules?|calendars?|flights?|trains?|rooms?|stops?|legs?|segments?|ingredients?|assignments?|notifications?|shoes|correspondence|files?|documents?|mail|messages?|contacts?|stocks?|cash)\b)"##
    static let groupConditions = ##"\b(?:only if|unless|in that case|would it be possible to|or maybe|no wait|never mind|scratch that)\b"##
    static let groupRetraction = ##"^no(?:[,.!?]| )"##
    static let sentence = ##"(?<=[.!?])\s+"##
    static let concurrency = ##"(?<evidence>\bthe (?<subject>[a-z][a-z-]*(?: [a-z][a-z-]*){0,5}) (?:can|will) (?<action>[a-z][a-z-]*) while (?:(?:i['’]m|we['’]re|i'm|we are|i am) doing everything else|i do everything else|we do everything else|the other steps (?:happen|run))(?:, so (?:that|its) (?:step )?time stays the same)?)[.!]?[ \t]*$"##
    static let item = ##"(?<order>[0-9]{1,2})\. (?<label>[a-z][a-z-]*(?: [a-z][a-z-]*){0,5}): (?<duration>(?:[0-9]{1,4} hours?(?: and [0-9]{1,4} minutes?)?|[0-9]{1,4} minutes?)(?: \((?:[0-9]{1,4} hours?(?: and [0-9]{1,4} minutes?)?|[0-9]{1,4} minutes?)\))?)\.?$"##
    static let total = ##"(?<lead>Total(?: [a-z][a-z-]*){0,3} Time: )(?<duration>(?:[0-9]{1,4} hours?(?: and [0-9]{1,4} minutes?)?|[0-9]{1,4} minutes?)(?: \((?:[0-9]{1,4} hours?(?: and [0-9]{1,4} minutes?)?|[0-9]{1,4} minutes?)\))?)(?<period>\.?)$"##
    static let closing = ##"Let me know (?:if you have (?:any )?questions|when you finish each step)[.!]?"##
    static let minutesFormat = ##"[0-9]{1,4} minutes?$"##
    static let word = ##"[a-z][a-z-]*"##
    static let duration = ##"(?:[0-9]{1,4} hours?(?: and [0-9]{1,4} minutes?)?|[0-9]{1,4} minutes?)"##
}
