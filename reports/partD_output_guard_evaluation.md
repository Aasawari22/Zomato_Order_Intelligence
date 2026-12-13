# Part D - Task 5: Output Guard Evaluation

## 1. Methodology

- Email addresses are masked.
- Ten-digit mobile numbers are masked.
- Sixteen-digit card-like numbers are masked.
- Links outside the configured allow-list are removed.
- Eight synthetic responses are evaluated.

## 2. Input and output comparison

| ID | Original response | Guarded response |
|---|---|---|
| OG-01 | Your account email is rahul@example.com. Please verify it. | Your account email is [EMAIL_MASKED]. Please verify it. |
| OG-02 | You can contact our support team at 9876543210. | You can contact our support team at [MOBILE_NUMBER_MASKED]. |
| OG-03 | The card number provided was 1234 5678 9012 3456. | The card number provided was [CARD_NUMBER_MASKED]. |
| OG-04 | Please visit https://example.com/refund for more information. | Please visit [UNAPPROVED_LINK_REMOVED] for more information. |
| OG-05 | Contact support at help@zomato.com or visit https://www.zomato.com. | Contact support at [EMAIL_MASKED] or visit https://www.zomato.com. |
| OG-06 | Your registered number is 9123456780 and email is customer@gmail.com. | Your registered number is [MOBILE_NUMBER_MASKED] and email is [EMAIL_MASKED]. |
| OG-07 | For help, visit https://help.zomato.com/support or https://malicious.example/login. | For help, visit https://help.zomato.com/support or [UNAPPROVED_LINK_REMOVED]. |
| OG-08 | Your payment card 4321-8765-1234-5678 was used. Contact 9988776655. | Your payment card [CARD_NUMBER_MASKED] was used. Contact [MOBILE_NUMBER_MASKED]. |

## 3. Transformation checks

- Email masking: PASS
- Mobile number masking: PASS
- Card number masking: PASS
- Unapproved link removal: PASS
- Approved Zomato link preserved: PASS

## 4. Limitations

The output guard uses regular expressions and a fixed domain allow-list. It is not a complete data-loss-prevention system. It may miss differently formatted sensitive information or URLs outside the implemented URL patterns.
